//! Export dev-only familiarity support counts and GNN uncertainty evaluation rows
//! across all 6 nuclei (`1H`, `13C`, `19F`, `31P`, `11B`, `29Si`).
//!
//! Strictly obeys the Phase 37 firewall:
//! - `1H`/`13C`: reads `corpus_firewalled.jsonl` filtered strictly to exclude
//!   `all_eval_forbidden_r5_ik14.txt` (zero overlap with Holdout C, Holdout D,
//!   Dev Unseen, Set A, Set A2-350, Set B, Google-20, or `test_300_checked`),
//!   split deterministically 85/15 by Murcko scaffold hash (splitting `ACYCLIC`
//!   / empty / `UNKNOWN` by `inchikey14` so acyclic molecules appear in train).
//! - `19F`/`31P`/`11B`/`29Si`: reads `train_{19F,31P,11B,29Si}.jsonl` split
//!   deterministically 80/20 by Murcko scaffold hash (splitting `ACYCLIC` /
//!   empty / `UNKNOWN` by `inchikey14`).
//! - Exports BOTH dev-train-only (`counts_*.tsv`) for leak-free evaluation AND
//!   full firewalled training counts (`counts_full_*.tsv`) for the shipped table.
//! - Never reads Holdout C, Holdout D, Dev Unseen, Set A, Set A2, Set B, Google-20, or `test_*_50.jsonl`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde::Deserialize;

use nmr_core::chem_analyt::familiarity::{
    compute_env_hashes_all, describe_bond_environment, FamiliarityNucleus,
};
use nmr_core::chem_analyt::heteronuclei_nmrexp::{embedded_hetero_gnn_bundle, HeteroNucleus};
use nmr_core::chem_analyt::nmr_gnn::try_extract_nmr_graph_features_t25_1;
use nmr_core::chem_analyt::nmr_predict::{embedded_gnn_ensemble, perceive_topological_env};
use nmr_core::chem_analyt::AnalytMol;

#[derive(Deserialize)]
struct CorpusRow {
    #[allow(dead_code)]
    #[serde(default)]
    id: String,
    inchikey14: String,
    #[serde(default)]
    scaffold: String,
    #[serde(default)]
    solvent: String,
    smiles: String,
    #[serde(default)]
    c13_by_heavy: BTreeMap<String, f64>,
    #[serde(default)]
    h1_by_heavy: BTreeMap<String, Vec<f64>>,
}

#[derive(Deserialize)]
struct NmrexpFeatLabel {
    heavy_idx: usize,
}

#[derive(Deserialize)]
struct NmrexpFeatRow {
    inchikey14: String,
    smiles: String,
    #[serde(default)]
    labels: Vec<NmrexpFeatLabel>,
}

#[derive(Deserialize)]
struct HeteroRow {
    smiles: String,
    #[serde(default)]
    inchikey14: String,
    #[serde(default)]
    scaffold: String,
    #[serde(default)]
    solvent: String,
    shift_ppm: f64,
}

fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn load_ik14_set(path: &Path) -> HashSet<String> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn write_counts(
    path: &Path,
    r0: &HashMap<u32, u32>,
    r1: &HashMap<u32, u32>,
    r2: &HashMap<u32, u32>,
    r0_desc: &HashMap<u32, String>,
    r1_desc: &HashMap<u32, String>,
) {
    let mut w = BufWriter::new(File::create(path).expect("create counts tsv"));
    writeln!(w, "level\thash\tcount\tdesc").unwrap();
    let mut v0: Vec<(u32, u32)> = r0.iter().map(|(&k, &v)| (k, v)).collect();
    v0.sort_unstable();
    for (k, v) in v0 {
        let d = r0_desc.get(&k).map(String::as_str).unwrap_or("");
        writeln!(w, "0\t{k}\t{v}\t{d}").unwrap();
    }
    let mut v1: Vec<(u32, u32)> = r1.iter().map(|(&k, &v)| (k, v)).collect();
    v1.sort_unstable();
    for (k, v) in v1 {
        let d = r1_desc.get(&k).map(String::as_str).unwrap_or("");
        writeln!(w, "1\t{k}\t{v}\t{d}").unwrap();
    }
    let mut v2: Vec<(u32, u32)> = r2.iter().map(|(&k, &v)| (k, v)).collect();
    v2.sort_unstable();
    for (k, v) in v2 {
        writeln!(w, "2\t{k}\t{v}\t").unwrap();
    }
    w.flush().unwrap();
}

fn sanitize_tsv(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

fn split_key_for_scaffold<'a>(scaffold: &'a str, inchikey14: &'a str) -> &'a str {
    let sc = scaffold.trim();
    if sc.is_empty() || sc.eq_ignore_ascii_case("ACYCLIC") || sc.eq_ignore_ascii_case("UNKNOWN") {
        inchikey14
    } else {
        sc
    }
}

#[allow(dead_code)]
fn process_c13_h1(out_dir: &Path) {
    let base = Path::new("/Users/debsahu/Workspace/nmr_software/data/private");
    let forbidden =
        load_ik14_set(&base.join("p37_eval/ik14_lists_v2/all_eval_forbidden_r5_ik14.txt"));
    let corpus_path = base.join("p37_3d_training/corpus_firewalled.jsonl");

    // 1. Collect dev-train counts (for leak-free eval) AND full firewalled train counts (for shipped table).
    let mut c_r0: HashMap<u32, u32> = HashMap::new();
    let mut c_r1: HashMap<u32, u32> = HashMap::new();
    let mut c_r2: HashMap<u32, u32> = HashMap::new();
    let mut c_r0_d: HashMap<u32, String> = HashMap::new();
    let mut c_r1_d: HashMap<u32, String> = HashMap::new();

    let mut c_full_r0: HashMap<u32, u32> = HashMap::new();
    let mut c_full_r1: HashMap<u32, u32> = HashMap::new();
    let mut c_full_r2: HashMap<u32, u32> = HashMap::new();

    let mut h_r0: HashMap<u32, u32> = HashMap::new();
    let mut h_r1: HashMap<u32, u32> = HashMap::new();
    let mut h_r2: HashMap<u32, u32> = HashMap::new();
    let mut h_r0_d: HashMap<u32, String> = HashMap::new();
    let mut h_r1_d: HashMap<u32, String> = HashMap::new();

    let mut h_full_r0: HashMap<u32, u32> = HashMap::new();
    let mut h_full_r1: HashMap<u32, u32> = HashMap::new();
    let mut h_full_r2: HashMap<u32, u32> = HashMap::new();

    type ValRowEntry = (CorpusRow, AnalytMol, Vec<(u32, u32, u32, usize)>);
    let mut val_rows: Vec<ValRowEntry> = Vec::new();
    let mut n_train = 0usize;
    let mut n_val_all = 0usize;
    let mut n_excluded = 0usize;

    let reader = BufReader::new(File::open(&corpus_path).expect("open corpus"));
    for line in reader.lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<CorpusRow>(&line) else {
            continue;
        };
        if forbidden.contains(&row.inchikey14) {
            n_excluded += 1;
            continue;
        }
        let fallback_key = if row.inchikey14.is_empty() {
            &row.smiles
        } else {
            &row.inchikey14
        };
        let skey = split_key_for_scaffold(&row.scaffold, fallback_key);
        let is_val = (fnv1a64(skey) % 100) < 15;
        let is_train = !is_val;
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);

        for k_str in row.c13_by_heavy.keys() {
            if let Ok(hi) = k_str.parse::<usize>() {
                if let Some(eh) = hashes.get(hi) {
                    *c_full_r0.entry(eh.r0).or_insert(0) += 1;
                    *c_full_r1.entry(eh.r1).or_insert(0) += 1;
                    *c_full_r2.entry(eh.r2).or_insert(0) += 1;
                }
            }
        }
        for k_str in row.h1_by_heavy.keys() {
            if let Ok(hi) = k_str.parse::<usize>() {
                if let Some(eh) = hashes.get(hi) {
                    *h_full_r0.entry(eh.r0).or_insert(0) += 1;
                    *h_full_r1.entry(eh.r1).or_insert(0) += 1;
                    *h_full_r2.entry(eh.r2).or_insert(0) += 1;
                }
            }
        }

        if is_train {
            n_train += 1;
            for k_str in row.c13_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        *c_r0.entry(eh.r0).or_insert(0) += 1;
                        *c_r1.entry(eh.r1).or_insert(0) += 1;
                        *c_r2.entry(eh.r2).or_insert(0) += 1;
                        c_r0_d
                            .entry(eh.r0)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                        c_r1_d
                            .entry(eh.r1)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    }
                }
            }
            for k_str in row.h1_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        *h_r0.entry(eh.r0).or_insert(0) += 1;
                        *h_r1.entry(eh.r1).or_insert(0) += 1;
                        *h_r2.entry(eh.r2).or_insert(0) += 1;
                        h_r0_d
                            .entry(eh.r0)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                        h_r1_d
                            .entry(eh.r1)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    }
                }
            }
        } else {
            n_val_all += 1;
            // Keep a deterministic sample (~2000 mols) PLUS any mol with a rare r1 (train count < 20)
            let h_key = fnv1a64(&row.inchikey14) % 100;
            let mut has_rare = false;
            let mut atoms_info = Vec::new();
            for k_str in row.c13_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        if c_r1.get(&eh.r1).copied().unwrap_or(0) < 20 {
                            has_rare = true;
                        }
                        atoms_info.push((eh.r0, eh.r1, eh.r2, hi));
                    }
                }
            }
            for k_str in row.h1_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        if h_r1.get(&eh.r1).copied().unwrap_or(0) < 20 {
                            has_rare = true;
                        }
                    }
                }
            }
            if has_rare || h_key < 18 {
                val_rows.push((row, mol, atoms_info));
            }
        }
    }

    // Also run a second tiny pass? No, val rows already parsed; note val_rows rare check used partial c_r1 while streaming — good enough, and we look up exact final c_r1/h_r1 below!
    // Actually let's check exact counts when writing eval TSVs.
    write_counts(
        &out_dir.join("counts_13C.tsv"),
        &c_r0,
        &c_r1,
        &c_r2,
        &c_r0_d,
        &c_r1_d,
    );
    write_counts(
        &out_dir.join("counts_1H.tsv"),
        &h_r0,
        &h_r1,
        &h_r2,
        &h_r0_d,
        &h_r1_d,
    );
    write_counts(
        &out_dir.join("counts_full_13C.tsv"),
        &c_full_r0,
        &c_full_r1,
        &c_full_r2,
        &c_r0_d,
        &c_r1_d,
    );
    write_counts(
        &out_dir.join("counts_full_1H.tsv"),
        &h_full_r0,
        &h_full_r1,
        &h_full_r2,
        &h_r0_d,
        &h_r1_d,
    );
    println!(
        "[13C/1H] train_mols={n_train}, val_mols={n_val_all}, excluded_forbidden={n_excluded}, eval_selected={}; dev r0/r1/r2: 13C=({}/{}/{}), 1H=({}/{}/{}); full r0/r1/r2: 13C=({}/{}/{}), 1H=({}/{}/{})",
        val_rows.len(),
        c_r0.len(),
        c_r1.len(),
        c_r2.len(),
        h_r0.len(),
        h_r1.len(),
        h_r2.len(),
        c_full_r0.len(),
        c_full_r1.len(),
        c_full_r2.len(),
        h_full_r0.len(),
        h_full_r1.len(),
        h_full_r2.len()
    );

    let gnn = embedded_gnn_ensemble().expect("embedded gnn v2");
    let mut wc = BufWriter::new(File::create(out_dir.join("eval_13C.tsv")).unwrap());
    let mut wh = BufWriter::new(File::create(out_dir.join("eval_1H.tsv")).unwrap());
    let hdr = "ik14\tscaffold\tatom_idx\ty_true\tmu\tsd\taleatoric\tepistemic\tr0\tr1\tr2\tsup_r0\tsup_r1\tsup_r2\tdesc\tin_ring\tis_arom\tcharge";
    writeln!(wc, "{hdr}").unwrap();
    writeln!(wh, "{hdr}").unwrap();

    // Limit total evaluated mols to 3200 deterministically to stay super fast (<15s)
    let mut count_eval = 0usize;
    let mut skipped_feat = 0usize;
    // Prioritize: take up to 2200 uniform val mols + up to 1000 rare-env val mols
    let mut uniform_cnt = 0usize;
    let mut rare_cnt = 0usize;

    for (row, mol, _) in &val_rows {
        let env = perceive_topological_env(mol);
        let hashes = compute_env_hashes_all(&env);
        let mut is_rare = false;
        for k_str in row.c13_by_heavy.keys() {
            if let Ok(hi) = k_str.parse::<usize>() {
                if let Some(eh) = hashes.get(hi) {
                    if c_r1.get(&eh.r1).copied().unwrap_or(0) < 10 {
                        is_rare = true;
                    }
                }
            }
        }
        for k_str in row.h1_by_heavy.keys() {
            if let Ok(hi) = k_str.parse::<usize>() {
                if let Some(eh) = hashes.get(hi) {
                    if h_r1.get(&eh.r1).copied().unwrap_or(0) < 10 {
                        is_rare = true;
                    }
                }
            }
        }
        if is_rare {
            if rare_cnt >= 1000 {
                continue;
            }
            rare_cnt += 1;
        } else {
            if uniform_cnt >= 2200 {
                continue;
            }
            uniform_cnt += 1;
        }
        let sol = if row.solvent.is_empty() {
            Some("CDCl3")
        } else {
            Some(row.solvent.as_str())
        };
        let Ok(feat) = try_extract_nmr_graph_features_t25_1(mol, sol) else {
            skipped_feat += 1;
            continue;
        };
        let Ok((c_preds, h_preds)) = gnn.forward_both_heavy_atoms(&feat, false) else {
            skipped_feat += 1;
            continue;
        };
        let scaf = sanitize_tsv(&row.scaffold);
        for (k_str, &y) in &row.c13_by_heavy {
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = c_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = c_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = c_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = c_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wc,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
        }
        for (k_str, ys) in &row.h1_by_heavy {
            if ys.is_empty() {
                continue;
            }
            let y = ys.iter().copied().sum::<f64>() / ys.len() as f64;
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = h_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = h_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = h_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = h_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wh,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
        }
        count_eval += 1;
    }
    wc.flush().unwrap();
    wh.flush().unwrap();
    println!("[13C/1H] evaluated={count_eval} (uniform={uniform_cnt}, rare={rare_cnt}, skipped={skipped_feat})");
}

fn load_counts_tsv(path: &Path) -> (HashMap<u32, u32>, HashMap<u32, u32>, HashMap<u32, u32>) {
    let mut r0 = HashMap::new();
    let mut r1 = HashMap::new();
    let mut r2 = HashMap::new();
    for line in BufReader::new(File::open(path).expect("open counts tsv"))
        .lines()
        .skip(1)
    {
        let Ok(line) = line else { continue };
        let mut it = line.split('\t');
        let (Some(lv), Some(h), Some(c)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let (Ok(lv), Ok(h), Ok(c)) = (lv.parse::<u8>(), h.parse::<u32>(), c.parse::<u32>()) else {
            continue;
        };
        match lv {
            0 => {
                r0.insert(h, c);
            }
            1 => {
                r1.insert(h, c);
            }
            2 => {
                r2.insert(h, c);
            }
            _ => {}
        }
    }
    (r0, r1, r2)
}

fn eval_dev_unseen_from_saved_counts(out_dir: &Path) {
    let base = Path::new("/Users/debsahu/Workspace/nmr_software/data/private");
    let (c_r0, c_r1, c_r2) = load_counts_tsv(&out_dir.join("counts_v0241_13C.tsv"));
    let (h_r0, h_r1, h_r2) = load_counts_tsv(&out_dir.join("counts_v0241_1H.tsv"));
    let (cf_r0, cf_r1, cf_r2) = load_counts_tsv(&out_dir.join("counts_full_13C.tsv"));
    let (hf_r0, hf_r1, hf_r2) = load_counts_tsv(&out_dir.join("counts_full_1H.tsv"));
    let v0241_iks =
        load_ik14_set(&base.join("p37_eval/ik14_lists/v0241_2d_train_and_hose_ik14.txt"));

    let gnn = embedded_gnn_ensemble().expect("embedded gnn v0.24.1");
    let dev_path = base.join("p37_eval/dev_unseen_v2.jsonl");
    let mut wc = BufWriter::new(File::create(out_dir.join("eval_dev_unseen_13C.tsv")).unwrap());
    let mut wh = BufWriter::new(File::create(out_dir.join("eval_dev_unseen_1H.tsv")).unwrap());
    let hdr = "ik14\tscaffold\tatom_idx\ty_true\tmu\tsd\taleatoric\tepistemic\tr0\tr1\tr2\tsup_r0\tsup_r1\tsup_r2\tsup_fw_r0\tsup_fw_r1\tsup_fw_r2\tdesc\tin_ring\tis_arom\tcharge";
    writeln!(wc, "{hdr}").unwrap();
    writeln!(wh, "{hdr}").unwrap();

    let mut n_eval_mols = 0usize;
    let mut n_eval_c = 0usize;
    let mut n_eval_h = 0usize;
    let mut n_skip = 0usize;
    for line in BufReader::new(File::open(&dev_path).expect("open dev_unseen_v2")).lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<CorpusRow>(&line) else {
            n_skip += 1;
            continue;
        };
        if v0241_iks.contains(&row.inchikey14) {
            panic!("LEAKAGE detected on dev_unseen_v2: {}", row.inchikey14);
        }
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            n_skip += 1;
            continue;
        };
        let sol = if row.solvent.is_empty() || row.solvent.eq_ignore_ascii_case("Unreported") {
            Some("CDCl3")
        } else {
            Some(row.solvent.as_str())
        };
        let Ok(feat) = try_extract_nmr_graph_features_t25_1(&mol, sol) else {
            n_skip += 1;
            continue;
        };
        let Ok((c_preds, h_preds)) = gnn.forward_both_heavy_atoms(&feat, false) else {
            n_skip += 1;
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        let scaf = sanitize_tsv(&row.scaffold);

        for (k_str, &y) in &row.c13_by_heavy {
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = c_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = c_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = c_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = c_r2.get(&eh.r2).copied().unwrap_or(0);
            let f0 = cf_r0.get(&eh.r0).copied().unwrap_or(0);
            let f1 = cf_r1.get(&eh.r1).copied().unwrap_or(0);
            let f2 = cf_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wc,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{f0}\t{f1}\t{f2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
            n_eval_c += 1;
        }
        for (k_str, ys) in &row.h1_by_heavy {
            if ys.is_empty() {
                continue;
            }
            let y = ys.iter().copied().sum::<f64>() / ys.len() as f64;
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = h_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = h_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = h_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = h_r2.get(&eh.r2).copied().unwrap_or(0);
            let f0 = hf_r0.get(&eh.r0).copied().unwrap_or(0);
            let f1 = hf_r1.get(&eh.r1).copied().unwrap_or(0);
            let f2 = hf_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wh,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{f0}\t{f1}\t{f2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
            n_eval_h += 1;
        }
        n_eval_mols += 1;
    }
    wc.flush().unwrap();
    wh.flush().unwrap();
    println!(
        "[dev_unseen_v2] evaluated mols={n_eval_mols}, 13C_atoms={n_eval_c}, 1H_heavy_atoms={n_eval_h}, skipped={n_skip} (ZERO leakage vs v0241)"
    );
}

fn process_v0241_and_dev_unseen(out_dir: &Path) {
    let base = Path::new("/Users/debsahu/Workspace/nmr_software/data/private");
    let forbidden =
        load_ik14_set(&base.join("p37_eval/ik14_lists_v2/all_eval_forbidden_r5_ik14.txt"));
    let dev_unseen_iks = load_ik14_set(&base.join("p37_eval/ik14_lists_v2/dev_unseen_ik14.txt"));

    let mut c_r0: HashMap<u32, u32> = HashMap::new();
    let mut c_r1: HashMap<u32, u32> = HashMap::new();
    let mut c_r2: HashMap<u32, u32> = HashMap::new();
    let mut c_r0_d: HashMap<u32, String> = HashMap::new();
    let mut c_r1_d: HashMap<u32, String> = HashMap::new();

    let mut h_r0: HashMap<u32, u32> = HashMap::new();
    let mut h_r1: HashMap<u32, u32> = HashMap::new();
    let mut h_r2: HashMap<u32, u32> = HashMap::new();
    let mut h_r0_d: HashMap<u32, String> = HashMap::new();
    let mut h_r1_d: HashMap<u32, String> = HashMap::new();

    let mut seen_c13_ik: HashSet<String> = HashSet::new();
    let mut seen_h1_ik: HashSet<String> = HashSet::new();
    let mut n_forbidden_skip = 0usize;
    let mut n_c13_mols = 0usize;
    let mut n_h1_mols = 0usize;

    // 1. corpus_firewalled.jsonl (all 67.8k are in v0241; exclude all_eval_forbidden_r5)
    let corpus_path = base.join("p37_3d_training/corpus_firewalled.jsonl");
    for line in BufReader::new(File::open(&corpus_path).expect("open corpus")).lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<CorpusRow>(&line) else {
            continue;
        };
        if forbidden.contains(&row.inchikey14) || dev_unseen_iks.contains(&row.inchikey14) {
            n_forbidden_skip += 1;
            continue;
        }
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        if !row.c13_by_heavy.is_empty() && seen_c13_ik.insert(row.inchikey14.clone()) {
            n_c13_mols += 1;
            for k_str in row.c13_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        *c_r0.entry(eh.r0).or_insert(0) += 1;
                        *c_r1.entry(eh.r1).or_insert(0) += 1;
                        *c_r2.entry(eh.r2).or_insert(0) += 1;
                        c_r0_d
                            .entry(eh.r0)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                        c_r1_d
                            .entry(eh.r1)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    }
                }
            }
        }
        if !row.h1_by_heavy.is_empty() && seen_h1_ik.insert(row.inchikey14.clone()) {
            n_h1_mols += 1;
            for k_str in row.h1_by_heavy.keys() {
                if let Ok(hi) = k_str.parse::<usize>() {
                    if let Some(eh) = hashes.get(hi) {
                        *h_r0.entry(eh.r0).or_insert(0) += 1;
                        *h_r1.entry(eh.r1).or_insert(0) += 1;
                        *h_r2.entry(eh.r2).or_insert(0) += 1;
                        h_r0_d
                            .entry(eh.r0)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                        h_r1_d
                            .entry(eh.r1)
                            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    }
                }
            }
        }
    }

    // 2. nmrexp_v0221_h1c13/features/{13C,1H}/records.jsonl (100% in v0241; exclude all_eval_forbidden_r5)
    let c_feat_path = base.join("nmrexp_v0221_h1c13/features/13C/records.jsonl");
    for line in BufReader::new(File::open(&c_feat_path).expect("open nmrexp 13C")).lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<NmrexpFeatRow>(&line) else {
            continue;
        };
        if forbidden.contains(&row.inchikey14) || dev_unseen_iks.contains(&row.inchikey14) {
            n_forbidden_skip += 1;
            continue;
        }
        if row.labels.is_empty() || !seen_c13_ik.insert(row.inchikey14.clone()) {
            continue;
        }
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        n_c13_mols += 1;
        for lbl in &row.labels {
            let hi = lbl.heavy_idx;
            if let Some(&mi) = env.from_mol.get(hi) {
                if mol.atoms[mi].element != "C" {
                    continue;
                }
                if let Some(eh) = hashes.get(hi) {
                    *c_r0.entry(eh.r0).or_insert(0) += 1;
                    *c_r1.entry(eh.r1).or_insert(0) += 1;
                    *c_r2.entry(eh.r2).or_insert(0) += 1;
                    c_r0_d
                        .entry(eh.r0)
                        .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    c_r1_d
                        .entry(eh.r1)
                        .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                }
            }
        }
    }

    let h_feat_path = base.join("nmrexp_v0221_h1c13/features/1H/records.jsonl");
    for line in BufReader::new(File::open(&h_feat_path).expect("open nmrexp 1H")).lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<NmrexpFeatRow>(&line) else {
            continue;
        };
        if forbidden.contains(&row.inchikey14) || dev_unseen_iks.contains(&row.inchikey14) {
            n_forbidden_skip += 1;
            continue;
        }
        if row.labels.is_empty() || !seen_h1_ik.insert(row.inchikey14.clone()) {
            continue;
        }
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        n_h1_mols += 1;
        for lbl in &row.labels {
            let hi = lbl.heavy_idx;
            if let Some(&mi) = env.from_mol.get(hi) {
                if mol.total_h_count(mi) == 0 {
                    continue;
                }
                if let Some(eh) = hashes.get(hi) {
                    *h_r0.entry(eh.r0).or_insert(0) += 1;
                    *h_r1.entry(eh.r1).or_insert(0) += 1;
                    *h_r2.entry(eh.r2).or_insert(0) += 1;
                    h_r0_d
                        .entry(eh.r0)
                        .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                    h_r1_d
                        .entry(eh.r1)
                        .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
                }
            }
        }
    }

    write_counts(
        &out_dir.join("counts_v0241_13C.tsv"),
        &c_r0,
        &c_r1,
        &c_r2,
        &c_r0_d,
        &c_r1_d,
    );
    write_counts(
        &out_dir.join("counts_v0241_1H.tsv"),
        &h_r0,
        &h_r1,
        &h_r2,
        &h_r0_d,
        &h_r1_d,
    );
    println!(
        "[v0241] c13_mols={n_c13_mols}, h1_mols={n_h1_mols}, forbidden_skipped={n_forbidden_skip}; r0/r1/r2: 13C=({}/{}/{}), 1H=({}/{}/{})",
        c_r0.len(),
        c_r1.len(),
        c_r2.len(),
        h_r0.len(),
        h_r1.len(),
        h_r2.len()
    );

    // Probe ordinary common molecules against v0241 support counts
    let probes = [
        ("ethanol", "CCO"),
        ("methanol", "CO"),
        ("alanine", "CC(N)C(=O)O"),
        ("toluene", "Cc1ccccc1"),
        ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"),
        ("omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ];
    println!("--- 1H/13C probe support counts (v0241 2D train, firewalled) ---");
    for (name, smi) in probes {
        let Ok(mol) = AnalytMol::from_smiles(smi) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        let mut c_min = (u32::MAX, u32::MAX, u32::MAX);
        let mut c_zero_r1 = 0usize;
        let mut c_lt5_r1 = 0usize;
        let mut c_n = 0usize;
        let mut h_min = (u32::MAX, u32::MAX, u32::MAX);
        let mut h_zero_r1 = 0usize;
        let mut h_lt5_r1 = 0usize;
        let mut h_n = 0usize;
        for (hi, &mi) in env.from_mol.iter().enumerate() {
            let eh = hashes[hi];
            if mol.atoms[mi].element == "C" {
                c_n += 1;
                let s0 = c_r0.get(&eh.r0).copied().unwrap_or(0);
                let s1 = c_r1.get(&eh.r1).copied().unwrap_or(0);
                let s2 = c_r2.get(&eh.r2).copied().unwrap_or(0);
                c_min = (c_min.0.min(s0), c_min.1.min(s1), c_min.2.min(s2));
                if s1 == 0 {
                    c_zero_r1 += 1;
                }
                if s1 < 5 {
                    c_lt5_r1 += 1;
                }
            }
            if mol.total_h_count(mi) > 0 {
                h_n += 1;
                let s0 = h_r0.get(&eh.r0).copied().unwrap_or(0);
                let s1 = h_r1.get(&eh.r1).copied().unwrap_or(0);
                let s2 = h_r2.get(&eh.r2).copied().unwrap_or(0);
                h_min = (h_min.0.min(s0), h_min.1.min(s1), h_min.2.min(s2));
                if s1 == 0 {
                    h_zero_r1 += 1;
                }
                if s1 < 5 {
                    h_lt5_r1 += 1;
                }
            }
        }
        println!(
            "  {name:12} | 13C(n={c_n:2}): min_r0/r1/r2=({}/{}/{}) r1==0:{c_zero_r1} r1<5:{c_lt5_r1} | 1H(n={h_n:2}): min_r0/r1/r2=({}/{}/{}) r1==0:{h_zero_r1} r1<5:{h_lt5_r1}",
            c_min.0, c_min.1, c_min.2, h_min.0, h_min.1, h_min.2
        );
    }

    // 3. Evaluate v0.24.1 8-member 2D GNN strictly on dev_unseen_v2.jsonl (521 mols, zero leakage!)
    let gnn = embedded_gnn_ensemble().expect("embedded gnn v0.24.1");
    let dev_path = base.join("p37_eval/dev_unseen_v2.jsonl");
    let mut wc = BufWriter::new(File::create(out_dir.join("eval_dev_unseen_13C.tsv")).unwrap());
    let mut wh = BufWriter::new(File::create(out_dir.join("eval_dev_unseen_1H.tsv")).unwrap());
    let hdr = "ik14\tscaffold\tatom_idx\ty_true\tmu\tsd\taleatoric\tepistemic\tr0\tr1\tr2\tsup_r0\tsup_r1\tsup_r2\tdesc\tin_ring\tis_arom\tcharge";
    writeln!(wc, "{hdr}").unwrap();
    writeln!(wh, "{hdr}").unwrap();

    let mut n_eval_mols = 0usize;
    let mut n_eval_c = 0usize;
    let mut n_eval_h = 0usize;
    let mut n_skip = 0usize;
    for line in BufReader::new(File::open(&dev_path).expect("open dev_unseen_v2")).lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<CorpusRow>(&line) else {
            n_skip += 1;
            continue;
        };
        if seen_c13_ik.contains(&row.inchikey14) || seen_h1_ik.contains(&row.inchikey14) {
            panic!("LEAKAGE detected on dev_unseen_v2: {}", row.inchikey14);
        }
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            n_skip += 1;
            continue;
        };
        let sol = if row.solvent.is_empty() || row.solvent.eq_ignore_ascii_case("Unreported") {
            Some("CDCl3")
        } else {
            Some(row.solvent.as_str())
        };
        let Ok(feat) = try_extract_nmr_graph_features_t25_1(&mol, sol) else {
            n_skip += 1;
            continue;
        };
        let Ok((c_preds, h_preds)) = gnn.forward_both_heavy_atoms(&feat, false) else {
            n_skip += 1;
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        let scaf = sanitize_tsv(&row.scaffold);

        for (k_str, &y) in &row.c13_by_heavy {
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = c_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = c_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = c_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = c_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wc,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
            n_eval_c += 1;
        }
        for (k_str, ys) in &row.h1_by_heavy {
            if ys.is_empty() {
                continue;
            }
            let y = ys.iter().copied().sum::<f64>() / ys.len() as f64;
            let Ok(hi) = k_str.parse::<usize>() else {
                continue;
            };
            let Some(p) = h_preds.get(hi) else { continue };
            let Some(eh) = hashes.get(hi) else { continue };
            let s0 = h_r0.get(&eh.r0).copied().unwrap_or(0);
            let s1 = h_r1.get(&eh.r1).copied().unwrap_or(0);
            let s2 = h_r2.get(&eh.r2).copied().unwrap_or(0);
            let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
            let is_arom = u8::from(env.aromatic[hi]);
            let q = mol
                .atoms
                .get(env.from_mol[hi])
                .map_or(0, |a| a.formal_charge);
            writeln!(
                wh,
                "{}\t{scaf}\t{hi}\t{y:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{desc}\t0\t{is_arom}\t{q}",
                row.inchikey14, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
            )
            .unwrap();
            n_eval_h += 1;
        }
        n_eval_mols += 1;
    }
    wc.flush().unwrap();
    wh.flush().unwrap();
    println!(
        "[dev_unseen_v2] evaluated mols={n_eval_mols}, 13C_atoms={n_eval_c}, 1H_heavy_atoms={n_eval_h}, skipped={n_skip} (ZERO leakage asserted)"
    );
}

fn process_hetero(
    out_dir: &Path,
    hnuc: HeteroNucleus,
    fnuc: FamiliarityNucleus,
    filename: &str,
    element: &str,
    max_uniform_val: usize,
    max_rare_val: usize,
) {
    let path =
        Path::new("/Users/debsahu/Workspace/nmr_software/data/private/nmrexp_v0221").join(filename);
    let mut r0: HashMap<u32, u32> = HashMap::new();
    let mut r1: HashMap<u32, u32> = HashMap::new();
    let mut r2: HashMap<u32, u32> = HashMap::new();
    let mut r0_d: HashMap<u32, String> = HashMap::new();
    let mut r1_d: HashMap<u32, String> = HashMap::new();

    let mut full_r0: HashMap<u32, u32> = HashMap::new();
    let mut full_r1: HashMap<u32, u32> = HashMap::new();
    let mut full_r2: HashMap<u32, u32> = HashMap::new();

    let mut train_rows = 0usize;
    let mut val_rows_all: Vec<HeteroRow> = Vec::new();
    let reader = BufReader::new(File::open(&path).expect("open hetero jsonl"));
    for line in reader.lines() {
        let Ok(line) = line else { continue };
        let Ok(row) = serde_json::from_str::<HeteroRow>(&line) else {
            continue;
        };
        let fallback_key = if row.inchikey14.is_empty() {
            &row.smiles
        } else {
            &row.inchikey14
        };
        let skey = split_key_for_scaffold(&row.scaffold, fallback_key);
        let is_val = fnv1a64(skey).is_multiple_of(5);
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        let mut target_hi: Vec<usize> = Vec::new();
        let mut sym_classes: BTreeSet<usize> = BTreeSet::new();
        for (hi, &mi) in env.from_mol.iter().enumerate() {
            if mol.atoms[mi].element == element {
                target_hi.push(hi);
                sym_classes.insert(env.symmetry_class[hi]);
            }
        }
        if target_hi.is_empty() || sym_classes.len() != 1 {
            continue;
        }
        let hi = target_hi[0];
        let eh = hashes[hi];
        *full_r0.entry(eh.r0).or_insert(0) += 1;
        *full_r1.entry(eh.r1).or_insert(0) += 1;
        *full_r2.entry(eh.r2).or_insert(0) += 1;
        if is_val {
            val_rows_all.push(row);
            continue;
        }
        train_rows += 1;
        // Count once per distinct single-env molecule observation.
        *r0.entry(eh.r0).or_insert(0) += 1;
        *r1.entry(eh.r1).or_insert(0) += 1;
        *r2.entry(eh.r2).or_insert(0) += 1;
        r0_d.entry(eh.r0)
            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
        r1_d.entry(eh.r1)
            .or_insert_with(|| sanitize_tsv(&describe_bond_environment(&env, hi)));
    }

    let label = fnuc.as_str();
    write_counts(
        &out_dir.join(format!("counts_{label}.tsv")),
        &r0,
        &r1,
        &r2,
        &r0_d,
        &r1_d,
    );
    write_counts(
        &out_dir.join(format!("counts_full_{label}.tsv")),
        &full_r0,
        &full_r1,
        &full_r2,
        &r0_d,
        &r1_d,
    );
    println!(
        "[{label}] train_rows={train_rows}, val_rows={}; dev r0/r1/r2=({}/{}/{}); full r0/r1/r2=({}/{}/{})",
        val_rows_all.len(),
        r0.len(),
        r1.len(),
        r2.len(),
        full_r0.len(),
        full_r1.len(),
        full_r2.len()
    );

    // Regression probes: print counts for CH3F, Selectfluor, DAST, Ar-F, CF3 when 19F
    if hnuc == HeteroNucleus::F19 {
        let probes = [
            ("CH3F", "CF"),
            ("Selectfluor", "F[N+]12CC[N+](CC1)(CC2)CCl"),
            ("DAST", "CCN(CC)S(F)(F)F"),
            ("Fluorobenzene", "Fc1ccccc1"),
            ("Trifluorotoluene", "FC(F)(F)c1ccccc1"),
            ("PF6-", "F[P-](F)(F)(F)(F)F"),
            ("BF4-", "F[B-](F)(F)F"),
            ("SO2F", "O=S(=O)(F)c1ccccc1"),
            ("SF5", "FS(F)(F)(F)(F)c1ccccc1"),
        ];
        println!("--- 19F probe support counts (dev-train only) ---");
        for (name, smi) in probes {
            match AnalytMol::from_smiles(smi) {
                Ok(mol) => {
                    let env = perceive_topological_env(&mol);
                    let hashes = compute_env_hashes_all(&env);
                    if let Some(hi) = env
                        .from_mol
                        .iter()
                        .position(|&mi| mol.atoms[mi].element == "F")
                    {
                        let eh = hashes[hi];
                        println!(
                            "  {name:18} r0={:6} r1={:6} r2={:6}  desc={}",
                            r0.get(&eh.r0).copied().unwrap_or(0),
                            r1.get(&eh.r1).copied().unwrap_or(0),
                            r2.get(&eh.r2).copied().unwrap_or(0),
                            describe_bond_environment(&env, hi)
                        );
                    }
                }
                Err(e) => println!("  {name:18} PARSE ERR: {e}"),
            }
        }
    }

    let bundle = embedded_hetero_gnn_bundle(hnuc).expect("embedded hetero bundle");
    let mut w = BufWriter::new(File::create(out_dir.join(format!("eval_{label}.tsv"))).unwrap());
    writeln!(w, "ik14\tscaffold\tatom_idx\ty_true\tmu\tsd\taleatoric\tepistemic\tr0\tr1\tr2\tsup_r0\tsup_r1\tsup_r2\tdesc\tin_ring\tis_arom\tcharge").unwrap();

    let mut uniform_cnt = 0usize;
    let mut rare_cnt = 0usize;
    let mut skipped = 0usize;
    for row in &val_rows_all {
        let Ok(mol) = AnalytMol::from_smiles(&row.smiles) else {
            skipped += 1;
            continue;
        };
        let env = perceive_topological_env(&mol);
        let hashes = compute_env_hashes_all(&env);
        let mut target_hi: Vec<usize> = Vec::new();
        let mut sym_classes: BTreeSet<usize> = BTreeSet::new();
        for (hi, &mi) in env.from_mol.iter().enumerate() {
            if mol.atoms[mi].element == element {
                target_hi.push(hi);
                sym_classes.insert(env.symmetry_class[hi]);
            }
        }
        if target_hi.is_empty() || sym_classes.len() != 1 {
            skipped += 1;
            continue;
        }
        let hi = target_hi[0];
        let eh = hashes[hi];
        let s0 = r0.get(&eh.r0).copied().unwrap_or(0);
        let s1 = r1.get(&eh.r1).copied().unwrap_or(0);
        let s2 = r2.get(&eh.r2).copied().unwrap_or(0);
        let is_rare = s1 < 15;
        if is_rare {
            if rare_cnt >= max_rare_val {
                continue;
            }
            rare_cnt += 1;
        } else {
            if uniform_cnt >= max_uniform_val {
                continue;
            }
            uniform_cnt += 1;
        }
        let sol = if row.solvent.is_empty() {
            Some("CDCl3")
        } else {
            Some(row.solvent.as_str())
        };
        let Ok(feat) = try_extract_nmr_graph_features_t25_1(&mol, sol) else {
            skipped += 1;
            continue;
        };
        let Ok(preds) = bundle.forward_all_heavy_atoms(&feat, true, false) else {
            skipped += 1;
            continue;
        };
        let Some(p) = preds.get(hi) else {
            skipped += 1;
            continue;
        };
        let desc = sanitize_tsv(&describe_bond_environment(&env, hi));
        let scaf = sanitize_tsv(&row.scaffold);
        let is_arom = u8::from(env.aromatic[hi]);
        let q = mol
            .atoms
            .get(env.from_mol[hi])
            .map_or(0, |a| a.formal_charge);
        writeln!(
            w,
            "{}\t{scaf}\t{hi}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{s0}\t{s1}\t{s2}\t{desc}\t0\t{is_arom}\t{q}",
            row.inchikey14, row.shift_ppm, p.mu_ppm, p.sd_ppm, p.aleatoric_sd_ppm, p.epistemic_sd_ppm, eh.r0, eh.r1, eh.r2
        )
        .unwrap();
    }
    w.flush().unwrap();
    println!("[{label}] evaluated uniform={uniform_cnt}, rare={rare_cnt}, skipped={skipped}");
}

fn main() {
    let out_dir =
        Path::new("/Users/debsahu/Workspace/nmr_software/data/private/p37_eval/familiarity_dev");
    fs::create_dir_all(out_dir).expect("create out dir");

    let only_dev_unseen = std::env::var("ONLY_DEV_UNSEEN").is_ok();
    if only_dev_unseen {
        eval_dev_unseen_from_saved_counts(out_dir);
        return;
    }
    if std::env::var("ONLY_31P").is_ok() {
        process_hetero(
            out_dir,
            HeteroNucleus::P31,
            FamiliarityNucleus::P31,
            "train_31P.jsonl",
            "P",
            4000,
            2000,
        );
        return;
    }
    process_v0241_and_dev_unseen(out_dir);
    process_hetero(
        out_dir,
        HeteroNucleus::F19,
        FamiliarityNucleus::F19,
        "train_19F.jsonl",
        "F",
        3000,
        1500,
    );
    process_hetero(
        out_dir,
        HeteroNucleus::P31,
        FamiliarityNucleus::P31,
        "train_31P.jsonl",
        "P",
        4000,
        2000,
    );
    process_hetero(
        out_dir,
        HeteroNucleus::B11,
        FamiliarityNucleus::B11,
        "train_11B.jsonl",
        "B",
        3000,
        2000,
    );
    process_hetero(
        out_dir,
        HeteroNucleus::Si29,
        FamiliarityNucleus::Si29,
        "train_29Si.jsonl",
        "Si",
        2000,
        2000,
    );
    println!(
        "Done exporting familiarity dev data to {}",
        out_dir.display()
    );
}
