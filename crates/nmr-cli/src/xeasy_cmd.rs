//! `ferric xeasy-import` and `ferric xeasy-export` CLI subcommands.
//!
//! Provenance: Clean-room original CLI wrapper around `nmr_core::xeasy_io`, based on
//! Bartels, Xia, Billeter, Güntert & Wüthrich (*J. Biomol. NMR* 1995, 6, 1–10) and open
//! XEASY/CARA `.prot` / `.peaks` ASCII interchange format specifications.

use std::path::{Path, PathBuf};

use nmr_core::nef::{read_nef_file, write_nef_file};
use nmr_core::nmrstar::{read_star_all_atoms, write_star};
use nmr_core::peaks::{read_peaks, write_peaks, Peak};
use nmr_core::xeasy_io::{
    from_nef_document, read_prot, read_xeasy_peaks, to_nef_document, write_prot, write_xeasy_peaks,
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

fn per_experiment_peaks_path(base: &Path, exp: &str) -> PathBuf {
    let parent = base.parent().unwrap_or_else(|| Path::new(""));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("peaks");
    let ext = base
        .extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("peaks");
    let exp_clean: String = exp
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    parent.join(format!("{stem}_{exp_clean}.{ext}"))
}

/// Run `ferric xeasy-import`.
///
/// Usage:
/// `ferric xeasy-import --prot <file.prot> [--peaks <file.peaks>] [--out-star <shifts.str>] [--out-peaks <peaks.tsv>] [--out-nef <out.nef>] [--exp <EXP>]`
pub fn run_xeasy_import_cli(args: &[String]) -> Result<(), String> {
    let mut prot_path: Option<PathBuf> = None;
    let mut peak_paths: Vec<PathBuf> = Vec::new();
    let mut out_star: Option<PathBuf> = None;
    let mut out_peaks: Option<PathBuf> = None;
    let mut out_nef: Option<PathBuf> = None;
    let mut exp_override: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prot" => prot_path = Some(PathBuf::from(require_value(args, &mut i, "--prot")?)),
            "--peaks" => peak_paths.push(PathBuf::from(require_value(args, &mut i, "--peaks")?)),
            "--out-star" => {
                out_star = Some(PathBuf::from(require_value(args, &mut i, "--out-star")?))
            }
            "--out-peaks" => {
                out_peaks = Some(PathBuf::from(require_value(args, &mut i, "--out-peaks")?))
            }
            "--out-nef" => out_nef = Some(PathBuf::from(require_value(args, &mut i, "--out-nef")?)),
            "--exp" => exp_override = Some(require_value(args, &mut i, "--exp")?),
            "--help" | "-h" => {
                println!(
                    "Usage: ferric xeasy-import --prot <file.prot> [--peaks <file.peaks>] [--out-star <shifts.str>] [--out-peaks <peaks.tsv>] [--out-nef <out.nef>] [--exp <EXP>]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown xeasy-import flag {other:?}")),
        }
        i += 1;
    }

    let prot_p = prot_path.ok_or("xeasy-import requires --prot <file.prot>")?;
    let prot = read_prot(&prot_p)?;
    let ref_data = prot.to_reference()?;

    let mut xeasy_lists: Vec<XeasyPeakList> = Vec::with_capacity(peak_paths.len());
    let mut flat_peaks: Vec<Peak> = Vec::new();
    for pp in &peak_paths {
        let pl = read_xeasy_peaks(pp)?;
        let converted = pl.to_peaks(exp_override.as_deref())?;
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
        let doc = to_nef_document(&proj, &prot, &xeasy_lists, exp_override.as_deref())?;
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
            from_nef_document(&doc)?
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
            for (idx, pl) in peak_lists.iter().enumerate() {
                let label = pl
                    .spectrum
                    .clone()
                    .unwrap_or_else(|| format!("spec{}", idx + 1));
                let target = per_experiment_peaks_path(&opp, &label);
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
