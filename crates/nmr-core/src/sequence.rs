//! Sequence parsing utilities for FASTA / 1-letter strings and 3-letter `.seq` files.
//!
//! Clean-room implementation based on `docs/specs/01-data-io.md` and IUPAC-IUBMB amino-acid
//! nomenclature, supporting protonation/disulfide/terminal residue aliases, arbitrary starting
//! residue numbers (negative, zero, or positive), residue numbering gaps, and comments (`#`, `!`).

use std::fs;
use std::path::Path;

use crate::priors::one_to_three;

/// Normalize a canonical 3-letter residue code or common NMR/MD variant alias to its canonical
/// 3-letter BMRB residue name (`ALA`..`VAL`).
///
/// Normalized aliases:
/// - Histidine protonation states: `HID`, `HIE`, `HIP`, `HSD`, `HSE`, `HSP` -> `HIS`
/// - Cysteine variants/disulfide: `CYSS`, `CYX`, `CYM` -> `CYS`
/// - Terminal proline: `CPRO` -> `PRO`
/// - Protonated acidic / neutral basic variants: `ASH` -> `ASP`, `GLH` -> `GLU`, `LYN` -> `LYS`
pub fn normalize_three_letter_residue(token: &str) -> Option<&'static str> {
    match token.trim().to_ascii_uppercase().as_str() {
        "ALA" => Some("ALA"),
        "ARG" => Some("ARG"),
        "ASN" => Some("ASN"),
        "ASP" | "ASH" => Some("ASP"),
        "CYS" | "CYSS" | "CYX" | "CYM" => Some("CYS"),
        "GLN" => Some("GLN"),
        "GLU" | "GLH" => Some("GLU"),
        "GLY" => Some("GLY"),
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => Some("HIS"),
        "ILE" => Some("ILE"),
        "LEU" => Some("LEU"),
        "LYS" | "LYN" => Some("LYS"),
        "MET" => Some("MET"),
        "PHE" => Some("PHE"),
        "PRO" | "CPRO" => Some("PRO"),
        "SER" => Some("SER"),
        "THR" => Some("THR"),
        "TRP" => Some("TRP"),
        "TYR" => Some("TYR"),
        "VAL" => Some("VAL"),
        _ => None,
    }
}

/// Return `true` when `seq_ids` has no numbering gaps (`seq_ids[k] == seq_ids[k - 1] + 1`).
#[inline]
pub fn seq_ids_contiguous(seq_ids: &[i32]) -> bool {
    seq_ids
        .windows(2)
        .all(|w| w[0].checked_add(1) == Some(w[1]))
}

/// Return `true` if sequence position `k_prev` is sequentially bonded to `k_prev + 1`.
///
/// When `seq_ids` is `None`, all positions `< len - 1` are treated as contiguous.
#[inline]
pub fn is_adjacent_pair(seq_ids: Option<&[i32]>, k_prev: usize) -> bool {
    match seq_ids {
        None => true,
        Some(ids) => match (ids.get(k_prev), ids.get(k_prev + 1)) {
            (Some(&cur), Some(&nxt)) => cur.checked_add(1) == Some(nxt),
            _ => false,
        },
    }
}

/// Return `Vec<bool>` of length `k_len.saturating_sub(1)` indicating whether edge `(e, e + 1)`
/// represents a contiguous peptide bond (`seq_ids[e + 1] == seq_ids[e] + 1`).
pub fn sequential_edges(k_len: usize, seq_ids: Option<&[i32]>) -> Vec<bool> {
    let n_edges = k_len.saturating_sub(1);
    match seq_ids {
        None => vec![true; n_edges],
        Some(ids) => (0..n_edges)
            .map(|e| {
                ids.get(e)
                    .zip(ids.get(e + 1))
                    .is_some_and(|(&cur, &nxt)| cur.checked_add(1) == Some(nxt))
            })
            .collect(),
    }
}

/// Read and parse a sequence file (numbered/unnumbered 3-letter `.seq`, FASTA, or 1-letter text).
pub fn read_sequence_file(
    path: &Path,
    first_seq_id: i32,
) -> Result<(Vec<String>, Vec<i32>), String> {
    let txt = fs::read_to_string(path)
        .map_err(|e| format!("failed to read sequence file {}: {e}", path.display()))?;
    parse_sequence_text(&txt, first_seq_id)
}

/// Parse protein sequence text, auto-detecting numbered 3-letter `.seq` format (`RESNAME RESNUM`),
/// unnumbered 3-letter token lists, FASTA, and raw 1-letter amino-acid sequences.
///
/// - Numbered `.seq`: lines of `RESNAME RESNUM` with optional `#` or `!` comments and blank lines.
///   Supports positive, zero, or negative starting numbers and arbitrary numbering gaps (strictly
///   increasing residue numbers are enforced).
/// - Unnumbered 3-letter tokens: whitespace/line-separated 3-letter residue names/aliases numbered
///   contiguously starting at `first_seq_id`.
/// - FASTA / 1-letter: `>` / `;` header/comment lines are skipped, optional `#`/`!` comments and
///   ASCII digits/whitespace are ignored, and letters are numbered contiguously starting at `first_seq_id`.
pub fn parse_sequence_text(
    text: &str,
    first_seq_id: i32,
) -> Result<(Vec<String>, Vec<i32>), String> {
    let mut saw_fasta_header = false;
    let mut cleaned_lines: Vec<(usize, Vec<&str>)> = Vec::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trim_start = raw_line.trim_start();
        if trim_start.starts_with('>') || trim_start.starts_with(';') {
            if trim_start.starts_with('>') {
                saw_fasta_header = true;
            }
            continue;
        }
        let without_comment = raw_line.split(['#', '!']).next().unwrap_or("");
        let trimmed = without_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if !toks.is_empty() {
            cleaned_lines.push((line_no, toks));
        }
    }

    if cleaned_lines.is_empty() {
        return Err("sequence contains no residues".to_string());
    }

    if !saw_fasta_header && looks_like_numbered_seq(&cleaned_lines) {
        return parse_numbered_seq(&cleaned_lines);
    }

    if !saw_fasta_header && looks_like_unnumbered_three_letter(&cleaned_lines) {
        return parse_unnumbered_three_letter(&cleaned_lines, first_seq_id);
    }

    parse_one_letter_lines(&cleaned_lines, first_seq_id)
}

fn looks_like_numbered_seq(lines: &[(usize, Vec<&str>)]) -> bool {
    let any_known_pair = lines.iter().any(|(_, toks)| {
        toks.len() == 2
            && normalize_three_letter_residue(toks[0]).is_some()
            && toks[1].parse::<i32>().is_ok()
    });
    let all_alpha_int_pairs = lines.iter().all(|(_, toks)| {
        toks.len() == 2
            && toks[0].chars().all(|c| c.is_ascii_alphabetic())
            && toks[1].parse::<i32>().is_ok()
    });
    any_known_pair || all_alpha_int_pairs
}

fn looks_like_unnumbered_three_letter(lines: &[(usize, Vec<&str>)]) -> bool {
    let total_tokens: usize = lines.iter().map(|(_, t)| t.len()).sum();
    if total_tokens == 0 {
        return false;
    }
    let all_known = lines
        .iter()
        .flat_map(|(_, t)| t.iter())
        .all(|tok| normalize_three_letter_residue(tok).is_some());
    if all_known {
        return true;
    }
    // Catch likely typos inside an otherwise clear 3-letter token list (>= 2 tokens, all 3-4 ASCII
    // letters, with at least one known 3-letter residue code) rather than falling back to 1-letter.
    let all_short_alpha = lines
        .iter()
        .flat_map(|(_, t)| t.iter())
        .all(|tok| (3..=4).contains(&tok.len()) && tok.chars().all(|c| c.is_ascii_alphabetic()));
    let known_count = lines
        .iter()
        .flat_map(|(_, t)| t.iter())
        .filter(|tok| normalize_three_letter_residue(tok).is_some())
        .count();
    total_tokens >= 2 && all_short_alpha && known_count * 2 >= total_tokens && known_count >= 1
}

fn parse_numbered_seq(lines: &[(usize, Vec<&str>)]) -> Result<(Vec<String>, Vec<i32>), String> {
    let mut sequence = Vec::with_capacity(lines.len());
    let mut seq_ids = Vec::with_capacity(lines.len());
    let mut prev_id: Option<i32> = None;

    for &(line_no, ref toks) in lines {
        if toks.len() != 2 {
            return Err(format!(
                "invalid numbered .seq line {line_no}: expected 'RESNAME RESNUM', got '{}'",
                toks.join(" ")
            ));
        }
        let res3 = normalize_three_letter_residue(toks[0])
            .ok_or_else(|| format!("unknown 3-letter residue '{}' on line {line_no}", toks[0]))?;
        let res_id: i32 = toks[1].parse::<i32>().map_err(|e| {
            format!(
                "invalid residue number '{}' for {res3} on line {line_no}: {e}",
                toks[1]
            )
        })?;
        if let Some(prev) = prev_id {
            if res_id == prev {
                return Err(format!(
                    "duplicate residue number {res_id} for {res3} on line {line_no} (must be strictly increasing)"
                ));
            }
            if res_id < prev {
                return Err(format!(
                    "non-monotonic residue number {res_id} after {prev} on line {line_no} (must be strictly increasing)"
                ));
            }
        }
        prev_id = Some(res_id);
        sequence.push(res3.to_string());
        seq_ids.push(res_id);
    }

    Ok((sequence, seq_ids))
}

fn parse_unnumbered_three_letter(
    lines: &[(usize, Vec<&str>)],
    first_seq_id: i32,
) -> Result<(Vec<String>, Vec<i32>), String> {
    let mut sequence = Vec::new();
    for &(line_no, ref toks) in lines {
        for &tok in toks {
            let res3 = normalize_three_letter_residue(tok)
                .ok_or_else(|| format!("unknown 3-letter residue '{tok}' on line {line_no}"))?;
            sequence.push(res3.to_string());
        }
    }
    let seq_ids = contiguous_seq_ids(first_seq_id, sequence.len())?;
    Ok((sequence, seq_ids))
}

fn parse_one_letter_lines(
    lines: &[(usize, Vec<&str>)],
    first_seq_id: i32,
) -> Result<(Vec<String>, Vec<i32>), String> {
    let mut sequence = Vec::new();
    for &(line_no, ref toks) in lines {
        for &tok in toks {
            for ch in tok.chars() {
                if ch.is_ascii_digit() {
                    continue;
                }
                if !ch.is_ascii_alphabetic() {
                    return Err(format!(
                        "unexpected character '{ch}' in sequence on line {line_no}"
                    ));
                }
                let res3 = one_to_three(ch);
                if res3 == "UNK" {
                    return Err(format!(
                        "unrecognized one-letter amino-acid code '{ch}' on line {line_no}"
                    ));
                }
                sequence.push(res3.to_string());
            }
        }
    }
    if sequence.is_empty() {
        return Err("sequence contains no amino-acid letters".to_string());
    }
    let seq_ids = contiguous_seq_ids(first_seq_id, sequence.len())?;
    Ok((sequence, seq_ids))
}

fn contiguous_seq_ids(first_seq_id: i32, len: usize) -> Result<Vec<i32>, String> {
    (0..len)
        .map(|offset| {
            let offset_i32 = i32::try_from(offset)
                .map_err(|_| format!("sequence length {len} exceeds i32 range"))?;
            first_seq_id.checked_add(offset_i32).ok_or_else(|| {
                format!("residue number overflow from start {first_seq_id} + {offset}")
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_numbered_seq_with_positive_start_gaps_comments_and_aliases() {
        let txt = "\
! Example numbered 3-letter sequence
# Header comment

MET 41 # N-terminal Met at 41
HID 42
HIE 43 ! gap next: 44..47 missing
HIP 48
HSD 49
HSE 50
HSP 51
CYSS 52
CYX 53
CYM 54
ASH 55
GLH 56
LYN 57
CPRO 58
";
        let (seq, ids) = parse_sequence_text(txt, 1).expect("valid numbered .seq");
        assert_eq!(
            seq,
            vec![
                "MET", "HIS", "HIS", "HIS", "HIS", "HIS", "HIS", "CYS", "CYS", "CYS", "ASP", "GLU",
                "LYS", "PRO",
            ]
        );
        assert_eq!(
            ids,
            vec![41, 42, 43, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58]
        );
        assert!(!seq_ids_contiguous(&ids));
        let edges = sequential_edges(seq.len(), Some(&ids));
        assert!(edges[0]); // 41 -> 42
        assert!(edges[1]); // 42 -> 43
        assert!(!edges[2]); // 43 -> 48 gap
        assert!(edges[3..].iter().all(|&e| e));
    }

    #[test]
    fn parses_numbered_seq_with_negative_and_zero_start() {
        let txt = "GLY -2\nSER -1\nALA 0\nVAL 1\n";
        let (seq, ids) = parse_sequence_text(txt, 100).expect("negative start .seq");
        assert_eq!(seq, vec!["GLY", "SER", "ALA", "VAL"]);
        assert_eq!(ids, vec![-2, -1, 0, 1]);
        assert!(seq_ids_contiguous(&ids));
    }

    #[test]
    fn parses_unnumbered_three_letter_tokens_from_first_seq_id() {
        let txt = "# unnumbered\nmet hid\ncyss\tcpro\n";
        let (seq, ids) = parse_sequence_text(txt, -3).expect("unnumbered 3-letter");
        assert_eq!(seq, vec!["MET", "HIS", "CYS", "PRO"]);
        assert_eq!(ids, vec![-3, -2, -1, 0]);
    }

    #[test]
    fn parses_fasta_and_raw_one_letter_from_first_seq_id() {
        let fasta = ">test_protein\nMQIFV KTLTG\n12345\n";
        let (seq, ids) = parse_sequence_text(fasta, 42).expect("FASTA with start 42");
        assert_eq!(
            seq,
            vec!["MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR", "LEU", "THR", "GLY"]
        );
        assert_eq!(ids, (42..52).collect::<Vec<_>>());
    }

    #[test]
    fn rejects_duplicate_and_non_monotonic_residue_numbers() {
        let dup = "ALA 42\nGLY 42\n";
        let err_dup = parse_sequence_text(dup, 1).expect_err("duplicate seq_id must fail");
        assert!(
            err_dup.to_ascii_lowercase().contains("duplicate"),
            "unexpected error: {err_dup}"
        );

        let desc = "ALA 42\nGLY 40\n";
        let err_desc = parse_sequence_text(desc, 1).expect_err("decreasing seq_id must fail");
        assert!(
            err_desc.to_ascii_lowercase().contains("non-monotonic"),
            "unexpected error: {err_desc}"
        );
    }

    #[test]
    fn rejects_unknown_three_letter_and_one_letter_residues() {
        assert!(parse_sequence_text("ALA 42\nFOO 43\n", 1).is_err());
        assert!(parse_sequence_text("ALA 42\nGLY\n", 1).is_err());
        assert!(parse_sequence_text("MQIFVZ", 1).is_err());
        assert!(parse_sequence_text("  # comment only\n! another\n", 1).is_err());
    }

    #[test]
    fn reads_seq_and_fasta_files_from_disk() {
        let dir = std::env::temp_dir().join(format!("ferric_seq_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let seq_path = dir.join("domain.seq");
        std::fs::write(
            &seq_path,
            "! Numbered 3-letter sequence\nGLY -2\nALA -1\n! gap 0..2 omitted\nSER 3\nVAL 4\n",
        )
        .expect("write .seq");
        let (seq, ids) = read_sequence_file(&seq_path, 1).expect("read numbered .seq");
        assert_eq!(seq, vec!["GLY", "ALA", "SER", "VAL"]);
        assert_eq!(ids, vec![-2, -1, 3, 4]);

        let fa_path = dir.join("domain.fasta");
        std::fs::write(&fa_path, ">domain\nMQIF\n").expect("write .fasta");
        let (fseq, fids) = read_sequence_file(&fa_path, 42).expect("read .fasta with start 42");
        assert_eq!(fseq, vec!["MET", "GLN", "ILE", "PHE"]);
        assert_eq!(fids, vec![42, 43, 44, 45]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
