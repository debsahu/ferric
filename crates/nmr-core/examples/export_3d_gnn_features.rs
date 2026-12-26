//! Parallel binary-slab 3D GNN feature exporter for FERRIC Phase 37 (`FNMR3D01`).
//!
//! Reads a strictly firewalled JSONL corpus (`corpus_firewalled.jsonl`), parses each
//! molecule with `AnalytMol::from_smiles`, verifies heavy-atom element alignment,
//! computes pure-2D-GNN baseline predictions (`embedded_gnn_ensemble()`), generates
//! deterministic 3D conformer ensembles via `conformer_gen`, extracts exact Rust
//! `extract_3d_graph_features` tensors for every conformer, and writes compact
//! little-endian binary slabs + `meta.jsonl` for fast PyTorch MPS training.
//!
//! Usage:
//! ```text
//! export_3d_gnn_features --in corpus.jsonl --out-dir slabs \
//!   [--n-conf 4] [--max-attempts 16] [--threads 18] [--temp-k 298.15]
//! ```

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use nmr_core::chem_analyt::conformer_gen::{generate_conformers_from_smiles, ConformerGenConfig};
use nmr_core::chem_analyt::conformer_gnn_3d::extract_3d_graph_features;
use nmr_core::chem_analyt::conformer_shifts::compute_boltzmann_weights;
use nmr_core::chem_analyt::nmr_predict::embedded_gnn_ensemble;
use nmr_core::chem_analyt::AnalytMol;
use serde::{Deserialize, Serialize};
use serde_json::json;

const MAX_RES_C13_ABS: f64 = 35.0;
const MAX_RES_H1_ABS: f64 = 5.0;

#[derive(Debug, Clone)]
struct Args {
    input: String,
    out_dir: String,
    n_conf: usize,
    max_attempts: usize,
    threads: usize,
    temp_k: f64,
    seed: u64,
    direct_mode: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut input = None;
    let mut out_dir = None;
    let mut n_conf = 4usize;
    let mut max_attempts = 16usize;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut temp_k = 298.15f64;
    let mut seed = 42u64;
    let mut direct_mode = false;

    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut next = |f: &str| it.next().ok_or_else(|| format!("missing value for {f}"));
        match flag.as_str() {
            "--in" => input = Some(next("--in")?),
            "--out-dir" => out_dir = Some(next("--out-dir")?),
            "--n-conf" => n_conf = next("--n-conf")?.parse().map_err(|_| "bad --n-conf")?,
            "--max-attempts" => {
                max_attempts = next("--max-attempts")?
                    .parse()
                    .map_err(|_| "bad --max-attempts")?
            }
            "--threads" => threads = next("--threads")?.parse().map_err(|_| "bad --threads")?,
            "--temp-k" => temp_k = next("--temp-k")?.parse().map_err(|_| "bad --temp-k")?,
            "--seed" => seed = next("--seed")?.parse().map_err(|_| "bad --seed")?,
            "--target-mode" => {
                let m = next("--target-mode")?;
                direct_mode = match m.as_str() {
                    "direct" => true,
                    "residual" => false,
                    _ => return Err(format!("invalid --target-mode: {m}")),
                };
            }
            "-h" | "--help" => {
                return Err(
                    "usage: export_3d_gnn_features --in <jsonl> --out-dir <dir> [--n-conf 4] [--max-attempts 16] [--threads N] [--temp-k 298.15] [--seed 42] [--target-mode residual|direct]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(Args {
        input: input.ok_or("missing --in")?,
        out_dir: out_dir.ok_or("missing --out-dir")?,
        n_conf,
        max_attempts,
        threads: threads.max(1),
        temp_k,
        seed,
        direct_mode,
    })
}

#[derive(Debug, Deserialize)]
struct InputRecord {
    id: String,
    source: String,
    inchikey14: String,
    #[serde(default)]
    inchikey27: String,
    scaffold: String,
    solvent: String,
    smiles: String,
    elements: Vec<String>,
    #[serde(default)]
    c13_by_heavy: BTreeMap<String, f64>,
    #[serde(default)]
    h1_by_heavy: BTreeMap<String, Vec<f64>>,
}

struct EncodedMol {
    id: String,
    source: String,
    inchikey14: String,
    inchikey27: String,
    scaffold: String,
    solvent: String,
    n_heavy: usize,
    total_h: usize,
    conf_weights: Vec<f32>,
    c13_targets: Vec<Option<f32>>,
    h1_targets: Vec<Option<f32>>,
    c13_base_2d: Vec<Option<f32>>,
    h1_base_2d: Vec<Option<f32>>,
    /// (h_local_idx_a, h_local_idx_b, target_lo, target_hi)
    diastereotopic_pairs: Vec<[f32; 4]>,
    // Per-conformer packed tensors
    x_nodes: Vec<Vec<f32>>,
    edge_indices: Vec<Vec<i32>>,
    edge_attrs: Vec<Vec<f32>>,
    x_h_geoms: Vec<Vec<f32>>,
    h_parents: Vec<Vec<i32>>,
    solvents: Vec<Vec<f32>>,
    n_edges: Vec<usize>,
}

#[derive(Serialize)]
struct ConfMeta {
    w: f32,
    node_off: usize,
    edge_off: usize,
    n_edges: usize,
    h_off: usize,
    solv_off: usize,
}

fn process_record(line: &str, idx: usize, args: &Args) -> Result<EncodedMol, &'static str> {
    let rec: InputRecord = serde_json::from_str(line).map_err(|_| "bad_json")?;
    let mol = AnalytMol::from_smiles(&rec.smiles).map_err(|_| "bad_smiles")?;
    let n_heavy = mol.atoms.len();
    if n_heavy != rec.elements.len() || n_heavy < 2 {
        return Err("atom_mismatch");
    }
    for (a, exp_el) in mol.atoms.iter().zip(&rec.elements) {
        if a.element != *exp_el {
            return Err("el_mismatch");
        }
    }

    // Pure 2D GNN baseline (NO HOSE memorization!)
    let ens = embedded_gnn_ensemble().map_err(|_| "gnn2d_missing")?;
    let (c13_preds, h1_preds, _) = ens
        .predict_both_with_scaffold_hash(&mol, Some(&rec.solvent), false)
        .map_err(|_| "gnn2d_fail")?;
    let mut base_c13 = vec![None::<f64>; n_heavy];
    for p in c13_preds {
        if p.mol_atom_idx < n_heavy && p.mu_ppm.is_finite() {
            base_c13[p.mol_atom_idx] = Some(p.mu_ppm);
        }
    }
    let mut base_h1 = vec![None::<f64>; n_heavy];
    for p in h1_preds {
        if p.mol_atom_idx < n_heavy && p.mu_ppm.is_finite() {
            base_h1[p.mol_atom_idx] = Some(p.mu_ppm);
        }
    }

    // Generate deterministic 3D conformers
    let cfg = ConformerGenConfig {
        n_conformers: args.n_conf,
        max_attempts: args.max_attempts,
        seed: args.seed.wrapping_add(idx as u64),
        ..Default::default()
    };
    let (mol_gen, gen_res) =
        generate_conformers_from_smiles(&rec.smiles, &cfg).map_err(|_| "conf_fail")?;
    if mol_gen.atoms.len() != n_heavy || gen_res.heavy_to_3d.len() != n_heavy {
        return Err("atom_mismatch");
    }
    let energies: Vec<f64> = gen_res
        .ensemble
        .conformers
        .iter()
        .map(|c| c.energy_kcal_mol)
        .collect();
    let weights = compute_boltzmann_weights(&energies, args.temp_k).map_err(|_| "boltz_fail")?;

    // Build target values (absolute shifts in direct mode, residuals in residual mode)
    let mut c13_targets = vec![None::<f32>; n_heavy];
    let c13_base_2d: Vec<Option<f32>> = base_c13.iter().map(|v| v.map(|x| x as f32)).collect();
    let mut any_label = false;
    for (k, &y_exp) in &rec.c13_by_heavy {
        if let Ok(hi) = k.parse::<usize>() {
            if hi < n_heavy && y_exp.is_finite() {
                if args.direct_mode {
                    if (-50.0..=300.0).contains(&y_exp) {
                        c13_targets[hi] = Some(y_exp as f32);
                        any_label = true;
                    }
                } else if let Some(y2d) = base_c13[hi] {
                    let res = y_exp - y2d;
                    if res.is_finite() && res.abs() <= MAX_RES_C13_ABS {
                        c13_targets[hi] = Some(res as f32);
                        any_label = true;
                    }
                }
            }
        }
    }

    // Extract 3D graph features for each conformer
    let mut x_nodes = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut edge_indices = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut edge_attrs = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut x_h_geoms = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut h_parents = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut solvents = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut n_edges = Vec::with_capacity(gen_res.ensemble.conformers.len());
    let mut ref_h_ranges: Option<Vec<[usize; 2]>> = None;
    let mut ref_total_h = 0usize;

    for conf in &gen_res.ensemble.conformers {
        let feat = extract_3d_graph_features(
            &mol_gen,
            Some(&rec.solvent),
            conf,
            &gen_res.heavy_to_3d,
            &gen_res.heavy_attached_h,
        )
        .map_err(|_| "feat_fail")?;
        if feat.num_heavy != n_heavy {
            return Err("feat_mismatch");
        }
        if let Some(ref hr) = ref_h_ranges {
            if *hr != feat.heavy_h_ranges {
                return Err("h_range_mismatch");
            }
        } else {
            ref_total_h = feat.h_parent_heavy.len();
            ref_h_ranges = Some(feat.heavy_h_ranges.clone());
        }
        let ne = feat.edge_index.len();
        let mut ei_flat = Vec::with_capacity(ne * 2);
        for &[s, d] in &feat.edge_index {
            ei_flat.push(s as i32);
            ei_flat.push(d as i32);
        }
        let hp_i32: Vec<i32> = feat.h_parent_heavy.iter().map(|&p| p as i32).collect();
        x_nodes.push(feat.x_node);
        edge_indices.push(ei_flat);
        edge_attrs.push(feat.edge_attr);
        x_h_geoms.push(feat.x_h_geom);
        h_parents.push(hp_i32);
        solvents.push(feat.solvent.to_vec());
        n_edges.push(ne);
    }

    let heavy_h_ranges = ref_h_ranges.ok_or("no_confs")?;
    let mut h1_targets = vec![None::<f32>; ref_total_h];
    let mut h1_base_2d = vec![None::<f32>; ref_total_h];
    for hi in 0..n_heavy {
        if let Some(y2d) = base_h1[hi] {
            let [hs, he] = heavy_h_ranges[hi];
            for slot in &mut h1_base_2d[hs..he] {
                *slot = Some(y2d as f32);
            }
        }
    }
    let mut diastereotopic_pairs = Vec::new();
    for (k, ys) in &rec.h1_by_heavy {
        if let Ok(hi) = k.parse::<usize>() {
            if hi < n_heavy && !ys.is_empty() {
                let [hs, he] = heavy_h_ranges[hi];
                if he > hs {
                    let y2d_opt = base_h1[hi];
                    if !args.direct_mode && y2d_opt.is_none() {
                        continue;
                    }
                    let y_off = if args.direct_mode {
                        0.0
                    } else {
                        y2d_opt.unwrap_or(0.0)
                    };
                    let max_abs = if args.direct_mode {
                        25.0
                    } else {
                        MAX_RES_H1_ABS
                    };
                    if ys.len() >= 2 && (he - hs) == 2 && (ys[1] - ys[0]).abs() >= 0.05 {
                        let t_lo = ys[0] - y_off;
                        let t_hi = ys[1] - y_off;
                        if t_lo.is_finite()
                            && t_hi.is_finite()
                            && t_lo.abs() <= max_abs
                            && t_hi.abs() <= max_abs
                        {
                            let t_mean = (0.5 * (t_lo + t_hi)) as f32;
                            h1_targets[hs] = Some(t_mean);
                            h1_targets[hs + 1] = Some(t_mean);
                            diastereotopic_pairs.push([
                                hs as f32,
                                (hs + 1) as f32,
                                t_lo as f32,
                                t_hi as f32,
                            ]);
                            any_label = true;
                        }
                    } else {
                        let y_mean = ys.iter().sum::<f64>() / ys.len() as f64;
                        let t = y_mean - y_off;
                        if t.is_finite() && t.abs() <= max_abs {
                            for slot in &mut h1_targets[hs..he] {
                                *slot = Some(t as f32);
                            }
                            any_label = true;
                        }
                    }
                }
            }
        }
    }

    if !any_label {
        return Err("no_valid_labels");
    }

    Ok(EncodedMol {
        id: rec.id,
        source: rec.source,
        inchikey14: rec.inchikey14,
        inchikey27: rec.inchikey27,
        scaffold: rec.scaffold,
        solvent: rec.solvent,
        n_heavy,
        total_h: ref_total_h,
        conf_weights: weights.into_iter().map(|w| w as f32).collect(),
        c13_targets,
        h1_targets,
        c13_base_2d,
        h1_base_2d,
        diastereotopic_pairs,
        x_nodes,
        edge_indices,
        edge_attrs,
        x_h_geoms,
        h_parents,
        solvents,
        n_edges,
    })
}

fn write_f32_slice(w: &mut BufWriter<File>, data: &[f32]) -> std::io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)
}

fn write_i32_slice(w: &mut BufWriter<File>, data: &[i32]) -> std::io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    let t0 = Instant::now();
    // Pre-warm 2D GNN once before spawning worker threads
    if let Err(e) = embedded_gnn_ensemble() {
        eprintln!("failed to load embedded 2D GNN: {e}");
        std::process::exit(1);
    }

    fs::create_dir_all(&args.out_dir).expect("create out-dir");
    let lines: Vec<String> = BufReader::new(File::open(&args.input).expect("open input"))
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();

    let total = lines.len();
    let ok_c = AtomicUsize::new(0);
    let skip_counts: [AtomicUsize; 6] = Default::default(); // mismatch, smiles, conf, feat, nolabel, other
    let mut encoded: Vec<Option<EncodedMol>> = (0..total).map(|_| None).collect();
    let n_threads = args.threads.min(total.max(1));
    let chunk_size = total.div_ceil(n_threads).max(1);

    eprintln!("export_3d_gnn_features: processing {total} molecules across {n_threads} threads...");

    thread::scope(|s| {
        let mut rem = encoded.as_mut_slice();
        let mut off = 0usize;
        let lines_ref = &lines;
        let args_ref = &args;
        let ok_ref = &ok_c;
        let skips_ref = &skip_counts;
        while !rem.is_empty() {
            let take = chunk_size.min(rem.len());
            let (slot, tail) = rem.split_at_mut(take);
            let base = off;
            off += take;
            rem = tail;
            s.spawn(move || {
                for (li, cell) in slot.iter_mut().enumerate() {
                    let gi = base + li;
                    match process_record(&lines_ref[gi], gi, args_ref) {
                        Ok(em) => {
                            *cell = Some(em);
                            let done = ok_ref.fetch_add(1, Ordering::Relaxed) + 1;
                            if done.is_multiple_of(5000) {
                                eprintln!(
                                    "  progress: {done}/{total} ({:.1}s)",
                                    t0.elapsed().as_secs_f64()
                                );
                            }
                        }
                        Err("atom_mismatch") | Err("el_mismatch") => {
                            skips_ref[0].fetch_add(1, Ordering::Relaxed);
                        }
                        Err("bad_smiles") => {
                            skips_ref[1].fetch_add(1, Ordering::Relaxed);
                        }
                        Err("conf_fail") => {
                            skips_ref[2].fetch_add(1, Ordering::Relaxed);
                        }
                        Err("feat_fail") | Err("feat_mismatch") | Err("h_range_mismatch") => {
                            skips_ref[3].fetch_add(1, Ordering::Relaxed);
                        }
                        Err("no_valid_labels") => {
                            skips_ref[4].fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            skips_ref[5].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    // Stream binary slabs deterministically in input order
    let out = Path::new(&args.out_dir);
    let mut f_xnode = BufWriter::new(File::create(out.join("x_node.bin")).expect("x_node"));
    let mut f_ei = BufWriter::new(File::create(out.join("edge_index.bin")).expect("ei"));
    let mut f_ea = BufWriter::new(File::create(out.join("edge_attr.bin")).expect("ea"));
    let mut f_xh = BufWriter::new(File::create(out.join("x_h_geom.bin")).expect("xh"));
    let mut f_hp = BufWriter::new(File::create(out.join("h_parent.bin")).expect("hp"));
    let mut f_solv = BufWriter::new(File::create(out.join("solvent.bin")).expect("solv"));
    let mut f_meta = BufWriter::new(File::create(out.join("meta.jsonl")).expect("meta"));

    let mut node_off = 0usize;
    let mut edge_off = 0usize;
    let mut h_off = 0usize;
    let mut solv_off = 0usize;
    let mut mol_written = 0usize;
    let mut conf_written = 0usize;

    for em in encoded.into_iter().flatten() {
        let mut confs_meta = Vec::with_capacity(em.conf_weights.len());
        for ci in 0..em.conf_weights.len() {
            write_f32_slice(&mut f_xnode, &em.x_nodes[ci]).expect("write x_node");
            write_i32_slice(&mut f_ei, &em.edge_indices[ci]).expect("write ei");
            write_f32_slice(&mut f_ea, &em.edge_attrs[ci]).expect("write ea");
            write_f32_slice(&mut f_xh, &em.x_h_geoms[ci]).expect("write xh");
            write_i32_slice(&mut f_hp, &em.h_parents[ci]).expect("write hp");
            write_f32_slice(&mut f_solv, &em.solvents[ci]).expect("write solv");
            confs_meta.push(ConfMeta {
                w: em.conf_weights[ci],
                node_off,
                edge_off,
                n_edges: em.n_edges[ci],
                h_off,
                solv_off,
            });
            node_off += em.n_heavy;
            edge_off += em.n_edges[ci];
            h_off += em.total_h;
            solv_off += 1;
            conf_written += 1;
        }
        let line = json!({
            "id": em.id,
            "source": em.source,
            "inchikey14": em.inchikey14,
            "inchikey27": em.inchikey27,
            "scaffold": em.scaffold,
            "solvent": em.solvent,
            "n_heavy": em.n_heavy,
            "total_h": em.total_h,
            "confs": confs_meta,
            "c13_targets": em.c13_targets,
            "h1_targets": em.h1_targets,
            "c13_base_2d": em.c13_base_2d,
            "h1_base_2d": em.h1_base_2d,
            "diastereotopic_pairs": em.diastereotopic_pairs,
        });
        writeln!(f_meta, "{line}").expect("write meta");
        mol_written += 1;
    }

    f_xnode.flush().unwrap();
    f_ei.flush().unwrap();
    f_ea.flush().unwrap();
    f_xh.flush().unwrap();
    f_hp.flush().unwrap();
    f_solv.flush().unwrap();
    f_meta.flush().unwrap();

    let summary = json!({
        "total_input": total,
        "mol_written": mol_written,
        "conf_written": conf_written,
        "total_nodes": node_off,
        "total_edges": edge_off,
        "total_h": h_off,
        "skip_mismatch": skip_counts[0].load(Ordering::Relaxed),
        "skip_bad_smiles": skip_counts[1].load(Ordering::Relaxed),
        "skip_conf_fail": skip_counts[2].load(Ordering::Relaxed),
        "skip_feat_fail": skip_counts[3].load(Ordering::Relaxed),
        "skip_no_labels": skip_counts[4].load(Ordering::Relaxed),
        "skip_other": skip_counts[5].load(Ordering::Relaxed),
        "elapsed_s": t0.elapsed().as_secs_f64(),
    });
    fs::write(out.join("summary.json"), summary.to_string()).unwrap();
    eprintln!("export_3d_gnn_features done: {summary}");
}
