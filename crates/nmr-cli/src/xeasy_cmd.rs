//! `ferric xeasy-import` and `ferric xeasy-export` CLI subcommands.
//!
//! Provenance: Clean-room original CLI wrapper around `nmr_core::xeasy_io`, based on
//! Bartels, Xia, Billeter, Güntert & Wüthrich (*J. Biomol. NMR* 1995, 6, 1–10) and open
//! XEASY/CARA `.prot` / `.peaks` ASCII interchange format specifications.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use nmr_core::nef::{read_nef_file, write_nef_file};
use nmr_core::nmrstar::{read_star_all_atoms, write_star};
use nmr_core::peaks::{read_peaks, write_peaks, Peak};
use nmr_core::sequence::parse_sequence_text;
use nmr_core::xeasy_io::{
    from_nef_document_with_warnings, parse_axes_spec, read_prot, read_xeasy_peaks,
    to_nef_document_with_warnings, unique_peak_list_filenames, write_prot, write_xeasy_peaks,
    ProtList, XeasyPeakList,
};

fn require_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn project_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("ferric_xeasy")
        .to_string()
}

fn load_seq_override(spec: &str) -> Result<BTreeMap<i32, String>, String> {
    let p = Path::new(spec);
    let raw = if p.is_file() {
        fs::read_to_string(p)
            .map_err(|e| format!("failed to read sequence file {}: {e}", p.display()))?
    } else {
        spec.to_string()
    };
    let (seq, ids) = parse_sequence_text(&raw, 1)?;
    Ok(ids
        .into_iter()
        .zip(seq)
        .map(|(sid, aa)| (sid, aa.to_ascii_uppercase()))
        .collect())
}

/// Run `ferric xeasy-import`.
///
/// Usage:
/// `ferric xeasy-import --prot <file.prot> [--seq <file.seq|fasta|SEQ>] [--peaks <file.peaks>] [--out-star <shifts.str>] [--out-peaks <peaks.tsv>] [--out-nef <out.nef>] [--exp <EXP>] [--axes <N,h,H>]`
pub fn run_xeasy_import_cli(args: &[String]) -> Result<(), String> {
    let mut prot_path: Option<PathBuf> = None;
    let mut seq_spec: Option<String> = None;
    let mut peak_paths: Vec<PathBuf> = Vec::new();
    let mut out_star: Option<PathBuf> = None;
    let mut out_peaks: Option<PathBuf> = None;
    let mut out_nef: Option<PathBuf> = None;
    let mut exp_override: Option<String> = None;
    let mut axes_spec: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prot" => prot_path = Some(PathBuf::from(require_value(args, &mut i, "--prot")?)),
            "--seq" => seq_spec = Some(require_value(args, &mut i, "--seq")?),
            "--peaks" => peak_paths.push(PathBuf::from(require_value(args, &mut i, "--peaks")?)),
            "--out-star" => {
                out_star = Some(PathBuf::from(require_value(args, &mut i, "--out-star")?))
            }
            "--out-peaks" => {
                out_peaks = Some(PathBuf::from(require_value(args, &mut i, "--out-peaks")?))
            }
            "--out-nef" => out_nef = Some(PathBuf::from(require_value(args, &mut i, "--out-nef")?)),
            "--exp" => exp_override = Some(require_value(args, &mut i, "--exp")?),
            "--axes" => axes_spec = Some(require_value(args, &mut i, "--axes")?),
            "--help" | "-h" => {
                println!(
                    "Usage: ferric xeasy-import --prot <file.prot> [--seq <file.seq|fasta|SEQ>] [--peaks <file.peaks>] [--out-star <shifts.str>] [--out-peaks <peaks.tsv>] [--out-nef <out.nef>] [--exp <EXP>] [--axes <SPEC>]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown xeasy-import flag {other:?}")),
        }
        i += 1;
    }

    let prot_p = prot_path.ok_or("xeasy-import requires --prot <file.prot>")?;
    let mut prot = read_prot(&prot_p)?;
    let seq_override = match seq_spec.as_deref() {
        Some(spec) => Some(load_seq_override(spec)?),
        None => None,
    };
    if let Some(ref ov) = seq_override {
        for e in &mut prot.entries {
            if e.res_name.is_none() {
                if let Some(rn) = ov.get(&e.res_seq) {
                    e.res_name = Some(rn.clone());
                }
            }
        }
    }
    let (ref_data, ref_warnings) = prot.to_reference_with_warnings(seq_override.as_ref())?;
    for w in &ref_warnings {
        eprintln!("warning: {w}");
    }

    let axes_override: Option<Vec<String>> = axes_spec.as_deref().map(parse_axes_spec);
    let mut xeasy_lists: Vec<XeasyPeakList> = Vec::with_capacity(peak_paths.len());
    let mut flat_peaks: Vec<Peak> = Vec::new();
    for pp in &peak_paths {
        let mut pl = read_xeasy_peaks(pp)?;
        let converted = pl.to_peaks_with_axes(exp_override.as_deref(), axes_override.as_deref())?;
        if let Some(ref ov) = axes_override {
            if ov.len() == 1 && ov[0].len() == pl.ndim {
                pl.axis_format_code = Some(ov[0].clone());
                pl.axis_names = ov[0].chars().map(|c| c.to_string()).collect();
            } else if ov.len() == pl.ndim {
                pl.axis_format_code = None;
                pl.axis_names = ov.clone();
            }
            pl.direct_proton_dim = None;
        }
        flat_peaks.extend(converted);
        xeasy_lists.push(pl);
    }

    println!(
        "Imported XEASY/CARA .prot '{}' ({} residues, {} assigned shifts, {} unassigned sentinel(s), {} peak list(s) / {} peaks)",
        prot_p.display(),
        ref_data.sequence.len(),
        prot.assigned_count(),
        prot.unassigned_count(),
        xeasy_lists.len(),
        flat_peaks.len()
    );

    if let Some(sp) = out_star {
        write_star(&sp, &ref_data, None)?;
        println!("  Wrote NMR-STAR v3 shifts -> {}", sp.display());
    }
    if let Some(pp) = out_peaks {
        write_peaks(&pp, &flat_peaks)?;
        println!(
            "  Wrote TSV peaks ({} rows) -> {}",
            flat_peaks.len(),
            pp.display()
        );
    }
    if let Some(np) = out_nef {
        let proj = project_stem(&prot_p);
        let (doc, nef_warnings) =
            to_nef_document_with_warnings(&proj, &prot, &xeasy_lists, exp_override.as_deref())?;
        for w in &nef_warnings {
            if !ref_warnings.contains(w) {
                eprintln!("warning: {w}");
            }
        }
        write_nef_file(&np, &doc)?;
        println!("  Wrote NEF v1.1 project -> {}", np.display());
    }

    Ok(())
}

/// Run `ferric xeasy-export`.
///
/// Usage:
/// `ferric xeasy-export (--star <shifts.str> | --nef <in.nef>) [--peaks <peaks.tsv>] [--out-prot <out.prot>] [--out-peaks <out.peaks>]`
pub fn run_xeasy_export_cli(args: &[String]) -> Result<(), String> {
    let mut star_path: Option<PathBuf> = None;
    let mut nef_path: Option<PathBuf> = None;
    let mut peaks_path: Option<PathBuf> = None;
    let mut out_prot: Option<PathBuf> = None;
    let mut out_peaks: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--star" => star_path = Some(PathBuf::from(require_value(args, &mut i, "--star")?)),
            "--nef" => nef_path = Some(PathBuf::from(require_value(args, &mut i, "--nef")?)),
            "--peaks" => peaks_path = Some(PathBuf::from(require_value(args, &mut i, "--peaks")?)),
            "--out-prot" => {
                out_prot = Some(PathBuf::from(require_value(args, &mut i, "--out-prot")?))
            }
            "--out-peaks" => {
                out_peaks = Some(PathBuf::from(require_value(args, &mut i, "--out-peaks")?))
            }
            "--help" | "-h" => {
                println!(
                    "Usage: ferric xeasy-export (--star <shifts.str> | --nef <in.nef>) [--peaks <peaks.tsv>] [--out-prot <out.prot>] [--out-peaks <out.peaks>]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown xeasy-export flag {other:?}")),
        }
        i += 1;
    }

    let (prot, mut peak_lists): (ProtList, Vec<XeasyPeakList>) = match (star_path, nef_path) {
        (Some(sp), None) => {
            let ref_data = read_star_all_atoms(&sp, None)?;
            (ProtList::from_reference(&ref_data), Vec::new())
        }
        (None, Some(np)) => {
            let doc = read_nef_file(&np)?;
            let (p, pls, warnings) = from_nef_document_with_warnings(&doc)?;
            for w in warnings {
                eprintln!("warning: {w}");
            }
            (p, pls)
        }
        (Some(_), Some(_)) => {
            return Err("xeasy-export accepts either --star or --nef, not both".to_string());
        }
        (None, None) => {
            return Err("xeasy-export requires --star <shifts.str> or --nef <in.nef>".to_string());
        }
    };

    if let Some(pp) = peaks_path {
        let peaks = read_peaks(&pp)?;
        peak_lists = XeasyPeakList::from_peaks_grouped(&peaks)?;
    }

    let total_peaks: usize = peak_lists.iter().map(|pl| pl.peaks.len()).sum();
    println!(
        "Prepared XEASY/CARA export ({} shifts, {} peak list(s) / {} peaks)",
        prot.assigned_count(),
        peak_lists.len(),
        total_peaks
    );

    if let Some(op) = out_prot {
        write_prot(&op, &prot)?;
        println!("  Wrote .prot shifts -> {}", op.display());
    }

    if let Some(opp) = out_peaks {
        if peak_lists.is_empty() {
            return Err("no peaks available to export for --out-peaks".to_string());
        }
        if peak_lists.len() == 1 {
            write_xeasy_peaks(&opp, &peak_lists[0])?;
            println!(
                "  Wrote {}D .peaks ({} peaks) -> {}",
                peak_lists[0].ndim,
                peak_lists[0].peaks.len(),
                opp.display()
            );
        } else {
            let parent = opp.parent().unwrap_or_else(|| Path::new(""));
            let stem = opp
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("peaks");
            let ext = opp
                .extension()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("peaks");
            let filenames = unique_peak_list_filenames(&peak_lists, stem, ext);
            for (pl, fname) in peak_lists.iter().zip(filenames) {
                let target = parent.join(fname);
                let label = pl.spectrum.as_deref().unwrap_or("spec");
                write_xeasy_peaks(&target, pl)?;
                println!(
                    "  Wrote {}D .peaks ({label}, {} peaks) -> {}",
                    pl.ndim,
                    pl.peaks.len(),
                    target.display()
                );
            }
        }
    }

    Ok(())
}
