//! Parallel 3D conformer dataset exporter for FERRIC chemical-shift training/evaluation.
//!
//! Reads a JSONL file of molecules containing `"smiles"` (preserving all input metadata fields
//! such as `"id"`, `"inchikey14"`, `"solvent"`, `"c13_targets"`, `"h1_targets"` verbatim),
//! generates deterministic 3D conformer ensembles via `nmr_core::chem_analyt::conformer_gen`,
//! and writes compact JSONL lines with coordinates rounded to 4 decimal places.
//!
//! Usage:
//! ```text
//! export_3d_conformers --in input.jsonl --out output.jsonl \
//!   [--n-conf 4] [--max-attempts 16] [--max-heavy 64] [--max-atoms 160] \
//!   [--threads N] [--seed 0]
//! ```

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use nmr_core::chem_analyt::conformer_gen::{
    generate_conformers_from_smiles, ConformerGenConfig, MAX_CONFORMER_GEN_ATOMS,
};
use nmr_core::chem_analyt::AnalytMol;
use serde_json::{json, Map, Value};

#[derive(Debug, Clone)]
struct Args {
    input: String,
    output: String,
    n_conf: usize,
    max_attempts: usize,
    max_heavy: usize,
    max_atoms: usize,
    threads: usize,
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut n_conf = 4usize;
    let mut max_attempts = 16usize;
    let mut max_heavy = 64usize;
    let mut max_atoms = 160usize;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut seed = 0u64;

    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let next_val = |it: &mut dyn Iterator<Item = String>, f: &str| -> Result<String, String> {
            it.next()
                .ok_or_else(|| format!("missing value for argument '{f}'"))
        };
        match flag.as_str() {
            "--in" => input = Some(next_val(&mut it, "--in")?),
            "--out" => output = Some(next_val(&mut it, "--out")?),
            "--n-conf" => {
                n_conf = next_val(&mut it, "--n-conf")?
                    .parse()
                    .map_err(|_| "invalid --n-conf".to_string())?;
            }
            "--max-attempts" => {
                max_attempts = next_val(&mut it, "--max-attempts")?
                    .parse()
                    .map_err(|_| "invalid --max-attempts".to_string())?;
            }
            "--max-heavy" => {
                max_heavy = next_val(&mut it, "--max-heavy")?
                    .parse()
                    .map_err(|_| "invalid --max-heavy".to_string())?;
            }
            "--max-atoms" => {
                max_atoms = next_val(&mut it, "--max-atoms")?
                    .parse()
                    .map_err(|_| "invalid --max-atoms".to_string())?;
            }
            "--threads" => {
                threads = next_val(&mut it, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads".to_string())?;
            }
            "--seed" => {
                seed = next_val(&mut it, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "-h" | "--help" => {
                return Err(
                    "usage: export_3d_conformers --in <jsonl> --out <jsonl> [--n-conf 4] [--max-attempts 16] [--max-heavy 64] [--max-atoms 160] [--threads N] [--seed 0]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Args {
        input: input.ok_or_else(|| "missing required --in <jsonl>".to_string())?,
        output: output.ok_or_else(|| "missing required --out <jsonl>".to_string())?,
        n_conf,
        max_attempts,
        max_heavy,
        max_atoms: max_atoms.min(MAX_CONFORMER_GEN_ATOMS),
        threads: threads.max(1),
        seed,
    })
}

#[inline]
fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn round_vec3(v: [f64; 3]) -> [f64; 3] {
    [round4(v[0]), round4(v[1]), round4(v[2])]
}

fn process_line(line: &str, line_idx: usize, args: &Args) -> Result<String, &'static str> {
    let parsed: Value = serde_json::from_str(line).map_err(|_| "bad_json")?;
    let mut obj: Map<String, Value> = match parsed {
        Value::Object(m) => m,
        _ => return Err("bad_json"),
    };
    let smiles = obj
        .get("smiles")
        .and_then(Value::as_str)
        .ok_or("missing_smiles")?
        .to_string();

    let mol_check = AnalytMol::from_smiles(&smiles).map_err(|_| "bad_smiles")?;
    let mut n_heavy = 0usize;
    let mut n_est_total = 0usize;
    for (i, a) in mol_check.atoms.iter().enumerate() {
        if matches!(a.element.as_str(), "H" | "D" | "T") {
            n_est_total += 1;
        } else {
            n_heavy += 1;
            n_est_total += 1 + mol_check.implicit_h_count(i) as usize;
        }
    }
    if n_heavy == 0 {
        return Err("empty_mol");
    }
    if n_heavy > args.max_heavy {
        return Err("too_many_heavy");
    }
    if n_est_total > args.max_atoms {
        return Err("too_many_atoms");
    }

    let cfg = ConformerGenConfig {
        n_conformers: args.n_conf,
        max_attempts: args.max_attempts,
        seed: args.seed.wrapping_add(line_idx as u64),
        ..Default::default()
    };

    let (_mol, res) = generate_conformers_from_smiles(&smiles, &cfg).map_err(|_| "gen_failed")?;
    let n_total = res.ensemble.conformers[0].atoms.len();
    let n_heavy_actual = res.heavy_to_3d.len();

    let conformers_json: Vec<Value> = res
        .ensemble
        .conformers
        .iter()
        .map(|c| {
            let coords: Vec<[f64; 3]> = c
                .atoms
                .iter()
                .map(|a| round_vec3(a.coords_angstrom))
                .collect();
            let aromatic_rings: Vec<Value> = c
                .aromatic_rings
                .iter()
                .map(|r| {
                    json!({
                        "center": round_vec3(r.center),
                        "normal": round_vec3(r.normal),
                        "intensity_factor": round4(r.intensity_factor),
                        "atom_indices": r.atom_indices,
                    })
                })
                .collect();
            let aniso_groups: Vec<Value> = c
                .anisotropic_groups
                .iter()
                .map(|g| {
                    json!({
                        "kind": g.kind,
                        "center": round_vec3(g.center),
                        "axis": round_vec3(g.axis),
                        "delta_chi_ppm_a3": round4(g.delta_chi_ppm_a3),
                        "excluded_atom_indices": g.excluded_atom_indices,
                    })
                })
                .collect();
            json!({
                "energy_kcal_mol": round4(c.energy_kcal_mol),
                "coords": coords,
                "aromatic_rings": aromatic_rings,
                "aniso_groups": aniso_groups,
            })
        })
        .collect();

    obj.insert("n_heavy".to_string(), json!(n_heavy_actual));
    obj.insert("n_total".to_string(), json!(n_total));
    obj.insert("heavy_attached_h".to_string(), json!(res.heavy_attached_h));
    obj.insert("conformers".to_string(), Value::Array(conformers_json));

    serde_json::to_string(&Value::Object(obj)).map_err(|_| "serialize_failed")
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };

    let t0 = Instant::now();
    let in_file = File::open(&args.input).unwrap_or_else(|e| {
        eprintln!("failed to open {}: {e}", args.input);
        std::process::exit(1);
    });
    let lines: Vec<String> = BufReader::new(in_file)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();

    let total = lines.len();
    let ok_count = AtomicUsize::new(0);
    let skip_bad_json = AtomicUsize::new(0);
    let skip_bad_smiles = AtomicUsize::new(0);
    let skip_bounds = AtomicUsize::new(0);
    let skip_gen_failed = AtomicUsize::new(0);

    let mut results: Vec<Option<String>> = vec![None; total];
    let n_threads = args.threads.min(total.max(1));

    thread::scope(|s| {
        let mut chunk_slices: Vec<(usize, &mut [Option<String>])> = Vec::with_capacity(n_threads);
        let chunk_size = total.div_ceil(n_threads).max(1);
        let mut rem = results.as_mut_slice();
        let mut offset = 0usize;
        while !rem.is_empty() {
            let take = chunk_size.min(rem.len());
            let (head, tail) = rem.split_at_mut(take);
            chunk_slices.push((offset, head));
            offset += take;
            rem = tail;
        }

        let lines_ref = &lines;
        let args_ref = &args;
        for (base_offset, slot) in chunk_slices {
            let ok_c = &ok_count;
            let bj_c = &skip_bad_json;
            let bs_c = &skip_bad_smiles;
            let bd_c = &skip_bounds;
            let gf_c = &skip_gen_failed;
            s.spawn(move || {
                for (local_i, out_cell) in slot.iter_mut().enumerate() {
                    let idx = base_offset + local_i;
                    match process_line(&lines_ref[idx], idx, args_ref) {
                        Ok(json_line) => {
                            *out_cell = Some(json_line);
                            ok_c.fetch_add(1, Ordering::Relaxed);
                        }
                        Err("bad_json") | Err("missing_smiles") | Err("empty_mol") => {
                            bj_c.fetch_add(1, Ordering::Relaxed);
                        }
                        Err("bad_smiles") => {
                            bs_c.fetch_add(1, Ordering::Relaxed);
                        }
                        Err("too_many_heavy") | Err("too_many_atoms") => {
                            bd_c.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            gf_c.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let out_file = File::create(&args.output).unwrap_or_else(|e| {
        eprintln!("failed to create {}: {e}", args.output);
        std::process::exit(1);
    });
    let mut writer = BufWriter::new(out_file);
    for line in results.into_iter().flatten() {
        writeln!(writer, "{line}").unwrap_or_else(|e| {
            eprintln!("write error: {e}");
            std::process::exit(1);
        });
    }
    writer.flush().unwrap_or_else(|e| {
        eprintln!("flush error: {e}");
        std::process::exit(1);
    });

    let elapsed = t0.elapsed().as_secs_f64();
    let ok = ok_count.load(Ordering::Relaxed);
    let rate = if elapsed > 0.0 {
        ok as f64 / elapsed
    } else {
        0.0
    };
    let ms_per_mol = if ok > 0 {
        elapsed * 1000.0 / ok as f64
    } else {
        0.0
    };

    eprintln!(
        "export_3d_conformers: total={total} ok={ok} skip_json={} skip_smiles={} skip_bounds={} skip_gen={} threads={n_threads} elapsed={elapsed:.2}s ({rate:.1} mol/s, {ms_per_mol:.2} ms/mol)",
        skip_bad_json.load(Ordering::Relaxed),
        skip_bad_smiles.load(Ordering::Relaxed),
        skip_bounds.load(Ordering::Relaxed),
        skip_gen_failed.load(Ordering::Relaxed),
    );
}
