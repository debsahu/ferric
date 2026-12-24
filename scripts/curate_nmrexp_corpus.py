#!/usr/bin/env python3
"""License-audited NMRexp corpus manifest builder with strict InChIKey-14
connectivity-layer deduplication firewall (Phase 35, T35.5).

Provenance & Clean-Room Attribution:
    Original pure-stdlib Python implementation.
    - Open dataset accepted fail-closed:
        * NMRexp (Wang, X. & Zhu, H., *Scientific Data* 2025,
          Zenodo ``10.5281/zenodo.17296666``): strictly ``CC-BY-4.0``.
    - Deduplication firewall blocks any candidate record whose 14-character
      InChIKey connectivity layer (``InChIKey-14``) matches a sealed Holdout C
      or external test set before manifest emission.
    - Manifest format: ``NMREXP-CORPUS-MANIFEST-V1`` with canonical sorted JSON
      serialization and order-independent FIPS 180-4 SHA-256 digest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

MANIFEST_FORMAT = "NMREXP-CORPUS-MANIFEST-V1"
ALLOWED_LICENSE = "CC-BY-4.0"
CANONICAL_DOI = "10.5281/zenodo.17296666"
SUPPORTED_NUCLEI: Tuple[str, ...] = ("1H", "13C", "19F", "31P", "11B", "29Si")

_INCHIKEY14_RE = re.compile(r"^[A-Z]{14}$")
_INCHIKEY_FULL_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")

_NUCLEUS_MAP: Dict[str, str] = {
    "1h": "1H",
    "h1": "1H",
    "13c": "13C",
    "c13": "13C",
    "19f": "19F",
    "f19": "19F",
    "31p": "31P",
    "p31": "31P",
    "11b": "11B",
    "b11": "11B",
    "29si": "29Si",
    "si29": "29Si",
}


class CorpusValidationError(ValueError):
    """Fail-closed validation error raised on license, schema, or leakage violations."""


def read_text_utf8_or_gb18030(path: Path) -> str:
    """Read text strictly as UTF-8, falling back to GB18030 (NMRexp checked CSVs).

    Fails closed with :class:`CorpusValidationError` on embedded NUL bytes or
    byte sequences invalid under both UTF-8 and GB18030.
    """
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise CorpusValidationError(f"{path}: corrupt input contains embedded NUL byte")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise CorpusValidationError(
                f"{path}: failed strict UTF-8 and GB18030 decoding ({exc})"
            ) from exc


def normalize_shift_text(raw: str) -> str:
    """Normalize GBK/mojibake en-dashes inside experimental NMR shift text to ASCII '-'."""
    return (
        raw.replace("\xa8C", "-")
        .replace("\u00a8C", "-")
        .replace("\u2013", "-")
    )


def normalize_inchikey14(raw: str) -> str:
    """Validate and extract the 14-character InChIKey connectivity layer.

    Accepts strictly either:
    - An exact 14-character uppercase ASCII connectivity block (``^[A-Z]{14}$``), or
    - A full 27-character standard InChIKey (``^[A-Z]{14}-[A-Z]{10}-[A-Z]$``).
    """
    if not isinstance(raw, str):
        raise CorpusValidationError(f"InChIKey must be a string, got {type(raw).__name__}")
    val = raw.strip()
    if _INCHIKEY14_RE.fullmatch(val):
        return val
    if _INCHIKEY_FULL_RE.fullmatch(val):
        return val[:14]
    raise CorpusValidationError(
        f"malformed InChIKey/InChIKey-14 {raw!r}; expected 14 uppercase ASCII letters "
        "or full 27-char standard InChIKey"
    )


def normalize_nucleus(raw: str) -> str:
    if not isinstance(raw, str):
        raise CorpusValidationError(f"nucleus must be a string, got {type(raw).__name__}")
    key = raw.strip().lower().replace("-", "")
    if key.endswith("nmr"):
        key = key[:-3].strip()
    nuc = _NUCLEUS_MAP.get(key)
    if nuc is None:
        raise CorpusValidationError(
            f"unsupported nucleus {raw!r}; expected one of {list(SUPPORTED_NUCLEI)}"
        )
    return nuc


def validate_license(record: Dict[str, Any]) -> str:
    lic = str(record.get("license", "")).strip()
    if lic != ALLOWED_LICENSE:
        rec_id = record.get("record_id", "?")
        raise CorpusValidationError(
            f"record {rec_id!r} rejected by license audit: license={lic!r}; "
            f"strictly {ALLOWED_LICENSE!r} is required"
        )
    return lic


def load_holdout_inchikeys(path: Optional[Path]) -> Set[str]:
    """Load sealed Holdout C / external test set InChIKey-14 identifiers from TXT or JSON."""
    if path is None:
        return set()
    text = read_text_utf8_or_gb18030(path)
    stripped = text.strip()
    if not stripped:
        return set()
    raw_items: List[str] = []
    if stripped.startswith("[") or stripped.startswith("{"):
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            raw_items = [str(x) for x in parsed]
        elif isinstance(parsed, dict) and isinstance(parsed.get("inchikey14"), list):
            raw_items = [str(x) for x in parsed["inchikey14"]]
        else:
            raise CorpusValidationError(
                "holdout JSON must be a list of InChIKeys or object with 'inchikey14' list"
            )
    else:
        for line in stripped.splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                raw_items.append(clean)
    return {normalize_inchikey14(item) for item in raw_items}


def load_records(
    path: Path,
    default_license: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load candidate NMRexp records from JSON array, JSONL, or native NMRexp CSV."""
    text = read_text_utf8_or_gb18030(path)
    stripped = text.strip()
    if not stripped:
        return []
    if path.suffix.lower() == ".csv":
        return _parse_nmrexp_csv_text(text, default_license=default_license)
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise CorpusValidationError("input JSON must be an array of record objects")
        if default_license:
            for obj in data:
                if isinstance(obj, dict) and not str(obj.get("license", "")).strip():
                    obj["license"] = default_license
        return data
    records: List[Dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        clean = line.strip()
        if not clean:
            continue
        obj = json.loads(clean)
        if not isinstance(obj, dict):
            raise CorpusValidationError(f"line {line_no}: expected JSON object")
        if default_license and not str(obj.get("license", "")).strip():
            obj["license"] = default_license
        records.append(obj)
    return records


def _parse_nmrexp_csv_text(
    text: str,
    default_license: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Map native NMRexp CSV columns into canonical curator record dicts."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []
    records: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=1):
        filename = (row.get("Filename") or row.get("filename") or "").strip()
        raw_record_id = (row.get("record_id") or "").strip()
        record_id = raw_record_id or (f"{filename}:{row_idx}" if filename else f"row-{row_idx}")
        smiles = (row.get("SMILES") or row.get("smiles") or "").strip()
        nucleus = (row.get("NMR_type") or row.get("nucleus") or "").strip()
        shift_text = normalize_shift_text(
            (row.get("NMR_shift_text") or row.get("shift_text") or "").strip()
        )
        solvent = (row.get("NMR_solvent") or row.get("solvent") or "").strip()
        frequency = (row.get("NMR_frequency") or row.get("frequency") or "").strip()
        atom_diff_env = (
            row.get("Atom_number_diff_env") or row.get("atom_number_diff_env") or ""
        ).strip()
        lic = (row.get("license") or "").strip() or (default_license or "").strip()
        rec: Dict[str, Any] = {
            "record_id": record_id,
            "filename": filename,
            "smiles": smiles,
            "nucleus": nucleus,
            "shift_text": shift_text,
            "solvent": solvent,
            "frequency": frequency,
            "atom_number_diff_env": atom_diff_env,
            "license": lic,
        }
        ik14 = (row.get("inchikey14") or "").strip()
        ik_full = (row.get("inchikey") or row.get("InChIKey") or "").strip()
        if ik14:
            rec["inchikey14"] = ik14
        elif ik_full:
            rec["inchikey"] = ik_full
        doi = (row.get("source_doi") or "").strip()
        if doi:
            rec["source_doi"] = doi
        records.append(rec)
    return records


def canonical_manifest_sha256(payload: Dict[str, Any]) -> str:
    """Compute order-independent canonical SHA-256 hex digest over manifest payload."""
    body = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(
    records: Iterable[Dict[str, Any]],
    holdout_keys: Iterable[str],
) -> Dict[str, Any]:
    """Validate, firewall-check, deduplicate, and assemble an NMREXP-CORPUS-MANIFEST-V1 dict."""
    holdout_set: Set[str] = {normalize_inchikey14(k) for k in holdout_keys}
    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    duplicates_dropped = 0
    unique_molecules: Set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise CorpusValidationError(f"record index {idx}: expected dict")
        record_id = str(rec.get("record_id", "")).strip()
        if not record_id:
            raise CorpusValidationError(f"record index {idx}: missing non-empty record_id")
        lic = validate_license(rec)
        raw_key = rec.get("inchikey14") or rec.get("inchikey")
        if raw_key is None:
            raise CorpusValidationError(f"record {record_id!r}: missing inchikey14/inchikey")
        ik14 = normalize_inchikey14(str(raw_key))

        # Fail-closed Holdout C / external test set leakage firewall.
        if ik14 in holdout_set:
            raise CorpusValidationError(
                f"leakage firewall rejected record {record_id!r}: "
                f"InChIKey-14 {ik14} overlaps sealed holdout set"
            )

        nucleus = normalize_nucleus(str(rec.get("nucleus", "")))
        doi = str(rec.get("source_doi", CANONICAL_DOI)).strip() or CANONICAL_DOI
        smiles = str(rec.get("smiles", "")).strip()
        solvent = str(rec.get("solvent", "")).strip()
        entry: Dict[str, Any] = {
            "record_id": record_id,
            "inchikey14": ik14,
            "nucleus": nucleus,
            "license": lic,
            "source_doi": doi,
            "smiles": smiles,
            "solvent": solvent,
        }
        shift_text_raw = rec.get("shift_text")
        if shift_text_raw is not None and str(shift_text_raw).strip():
            entry["shift_text"] = normalize_shift_text(str(shift_text_raw).strip())
        freq_raw = rec.get("frequency")
        if freq_raw is not None and str(freq_raw).strip():
            entry["frequency"] = str(freq_raw).strip()
        atom_env_raw = rec.get("atom_number_diff_env")
        if atom_env_raw is not None and str(atom_env_raw).strip():
            entry["atom_number_diff_env"] = str(atom_env_raw).strip()
        dedup_key = (ik14, nucleus)
        existing = deduped.get(dedup_key)
        if existing is None:
            deduped[dedup_key] = entry
            unique_molecules.add(ik14)
        else:
            duplicates_dropped += 1
            # Deterministic canonical winner independent of input order.
            if (entry["record_id"], entry["smiles"], entry["solvent"]) < (
                existing["record_id"],
                existing["smiles"],
                existing["solvent"],
            ):
                deduped[dedup_key] = entry

    entries = [deduped[k] for k in sorted(deduped.keys())]
    nucleus_counts: Dict[str, int] = {n: 0 for n in SUPPORTED_NUCLEI}
    for entry in entries:
        nucleus_counts[entry["nucleus"]] += 1

    manifest: Dict[str, Any] = {
        "format_version": MANIFEST_FORMAT,
        "source_dataset": "NMRexp (Wang & Zhu, Scientific Data 2025)",
        "source_doi": CANONICAL_DOI,
        "license_policy": ALLOWED_LICENSE,
        "holdout_inchikey14_count": len(holdout_set),
        "unique_molecule_count": len(unique_molecules),
        "record_count": len(entries),
        "duplicates_dropped": duplicates_dropped,
        "nucleus_counts": nucleus_counts,
        "entries": entries,
    }
    manifest["manifest_sha256"] = canonical_manifest_sha256(manifest)
    return manifest


def run_self_test() -> int:
    """Offline self-test proving firewall, license, format, dedup, and SHA-256 invariants."""
    sample_records = [
        {
            "record_id": "rec-f19-1",
            "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            "nucleus": "19F",
            "license": "CC-BY-4.0",
            "smiles": "FC(F)(F)c1ccccc1",
            "solvent": "CDCl3",
        },
        {
            "record_id": "rec-p31-1",
            "inchikey14": "RIOQSEWXXDEULN",
            "nucleus": "31P",
            "license": "CC-BY-4.0",
            "smiles": "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
            "solvent": "CDCl3",
        },
        {
            "record_id": "rec-b11-1",
            "inchikey14": "HXNFNHVCLZHTQV",
            "nucleus": "11B",
            "license": "CC-BY-4.0",
            "smiles": "OB(O)c1ccccc1",
            "solvent": "DMSO-d6",
        },
        {
            "record_id": "rec-si29-1",
            "inchikey14": "CZDYPVVCQNOREM",
            "nucleus": "29Si",
            "license": "CC-BY-4.0",
            "smiles": "C[Si](C)(C)OC",
            "solvent": "CDCl3",
        },
        {
            "record_id": "rec-h1-1",
            "inchikey14": "LFQSCWFLJHTTHZ",
            "nucleus": "1H",
            "license": "CC-BY-4.0",
            "smiles": "CCO",
            "solvent": "CDCl3",
        },
        {
            "record_id": "rec-c13-1",
            "inchikey14": "LFQSCWFLJHTTHZ",
            "nucleus": "13C",
            "license": "CC-BY-4.0",
            "smiles": "CCO",
            "solvent": "CDCl3",
        },
        # Duplicate (LFQSCWFLJHTTHZ, 1H) must be deterministically deduplicated.
        {
            "record_id": "rec-h1-2-dup",
            "inchikey14": "LFQSCWFLJHTTHZ",
            "nucleus": "1H",
            "license": "CC-BY-4.0",
            "smiles": "CCO",
            "solvent": "CDCl3",
        },
    ]
    holdout = ["ZRODGQXHKNJQKL"]

    # 1. Valid build + exact per-nucleus counts + deduplication.
    m1 = build_manifest(sample_records, holdout)
    assert m1["format_version"] == MANIFEST_FORMAT
    assert m1["license_policy"] == ALLOWED_LICENSE
    assert m1["record_count"] == 6, f"expected 6 deduped records, got {m1['record_count']}"
    assert m1["duplicates_dropped"] == 1
    assert m1["unique_molecule_count"] == 5
    for nuc in SUPPORTED_NUCLEI:
        assert m1["nucleus_counts"][nuc] == 1, f"expected 1 for {nuc}, got {m1['nucleus_counts']}"

    # 2. Order-independent canonical SHA-256 determinism across shuffled permutations.
    rng = random.Random(3505)
    for _ in range(8):
        shuffled = list(sample_records)
        rng.shuffle(shuffled)
        m_shuf = build_manifest(shuffled, holdout)
        assert m_shuf["manifest_sha256"] == m1["manifest_sha256"], (
            "manifest SHA-256 must be invariant to input record ordering"
        )
        assert m_shuf["entries"] == m1["entries"]

    # 3. Leakage firewall rejection (full 27-char key matching Holdout C InChIKey-14).
    leaked_record = {
        "record_id": "rec-leak",
        "inchikey": "ZRODGQXHKNJQKL-AAAAAAAAAZ-N",
        "nucleus": "19F",
        "license": "CC-BY-4.0",
        "smiles": "Fc1ccccc1",
    }
    try:
        build_manifest(sample_records + [leaked_record], holdout)
    except CorpusValidationError as exc:
        assert "leakage firewall" in str(exc)
    else:
        raise AssertionError("leakage firewall failed to reject Holdout C InChIKey-14 overlap")

    # 4. Non-CC-BY-4.0 license rejection.
    for bad_lic in ("CC-BY-NC-4.0", "GPL-3.0", "MIT", ""):
        bad_rec = {
            "record_id": f"rec-bad-lic-{bad_lic}",
            "inchikey14": "ABCDEFGHIJKLMN",
            "nucleus": "1H",
            "license": bad_lic,
            "smiles": "C",
        }
        try:
            build_manifest([bad_rec], holdout)
        except CorpusValidationError as exc:
            assert "license audit" in str(exc)
        else:
            raise AssertionError(f"license audit failed to reject {bad_lic!r}")

    # 5. Malformed InChIKey-14 rejection.
    for bad_ik in ("", "too-short", "abcdefghijklmn", "12345678901234", "ABCDEFGH1JKLMN", "ABCDEFGHIJKLMNO"):
        bad_rec = {
            "record_id": f"rec-bad-ik-{bad_ik}",
            "inchikey14": bad_ik,
            "nucleus": "13C",
            "license": "CC-BY-4.0",
            "smiles": "C",
        }
        try:
            build_manifest([bad_rec], holdout)
        except CorpusValidationError:
            pass
        else:
            raise AssertionError(f"InChIKey-14 validator failed to reject {bad_ik!r}")

    # 6. Malformed holdout key rejection.
    try:
        build_manifest(sample_records, ["bad_holdout"])
    except CorpusValidationError:
        pass
    else:
        raise AssertionError("holdout validator failed to reject malformed InChIKey-14")

    # 7. GB18030 decoding + en-dash normalization + native NMRexp CSV loading.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gb_bytes = b"8.52 \xa8C 8.49 (m, 1H)"
        gb_path = tmp_dir / "gb_sample.txt"
        gb_path.write_bytes(gb_bytes)
        decoded_gb = read_text_utf8_or_gb18030(gb_path)
        assert normalize_shift_text(decoded_gb) == "8.52 - 8.49 (m, 1H)", (
            f"unexpected GB18030 normalized shift text: {decoded_gb!r}"
        )
        assert normalize_shift_text("8.52 \xa8C 8.49 (m, 1H)") == "8.52 - 8.49 (m, 1H)"
        assert normalize_shift_text("8.52 ¨C 8.49 (m, 1H)") == "8.52 - 8.49 (m, 1H)"

        corrupt_path = tmp_dir / "corrupt.txt"
        corrupt_path.write_bytes(b"bad\x00bytes")
        try:
            read_text_utf8_or_gb18030(corrupt_path)
        except CorpusValidationError:
            pass
        else:
            raise AssertionError("read_text_utf8_or_gb18030 must reject embedded NUL bytes")

        csv_path = tmp_dir / "nmrexp_sample.csv"
        csv_header = (
            "Filename,SMILES,NMR_type,NMR_shift_text,NMR_solvent,"
            "NMR_frequency,Atom_number_diff_env,inchikey14\n"
        ).encode("ascii")
        csv_row = (
            b"10.1002_test,FC(F)(F)c1ccccc1,19F NMR,"
            b'"-62.50 \xa8C -62.40 (s, 3F)",CDCl3,376 MHz,1,BSYNRYMUTXBXSQ\n'
        )
        csv_path.write_bytes(csv_header + csv_row)
        csv_records = load_records(csv_path, default_license="CC-BY-4.0")
        assert len(csv_records) == 1
        rec = csv_records[0]
        assert rec["record_id"] == "10.1002_test:1"
        assert rec["smiles"] == "FC(F)(F)c1ccccc1"
        assert rec["nucleus"] == "19F NMR"
        assert rec["shift_text"] == "-62.50 - -62.40 (s, 3F)", f"got {rec['shift_text']!r}"
        assert rec["solvent"] == "CDCl3"
        assert rec["frequency"] == "376 MHz"
        assert rec["atom_number_diff_env"] == "1"
        assert rec["license"] == "CC-BY-4.0"
        m_csv = build_manifest(csv_records, holdout)
        assert m_csv["record_count"] == 1
        assert m_csv["nucleus_counts"]["19F"] == 1

        # CSV without license column and without default_license must fail closed.
        csv_no_lic = load_records(csv_path)
        try:
            build_manifest(csv_no_lic, holdout)
        except CorpusValidationError as exc:
            assert "license audit" in str(exc)
        else:
            raise AssertionError("CSV without license or --source-license must fail closed")

        # 8. CLI must require --holdout-inchikeys or explicit --no-holdout.
        import contextlib

        out_path = tmp_dir / "out.json"
        with contextlib.redirect_stderr(io.StringIO()):
            rc_missing_holdout = main(["--input", str(csv_path), "--output", str(out_path)])
        assert rc_missing_holdout != 0, "CLI must fail when neither holdout flag is supplied"
        with contextlib.redirect_stdout(io.StringIO()):
            rc_no_holdout = main(
                [
                    "--input",
                    str(csv_path),
                    "--output",
                    str(out_path),
                    "--source-license",
                    "CC-BY-4.0",
                    "--no-holdout",
                ]
            )
        assert rc_no_holdout == 0, "CLI must succeed with explicit --no-holdout"

    print(
        f"curate_nmrexp_corpus.py --self-test PASSED "
        f"(format={MANIFEST_FORMAT}, records={m1['record_count']}, "
        f"sha256={m1['manifest_sha256'][:16]}...)"
    )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a license-audited NMREXP-CORPUS-MANIFEST-V1 with InChIKey-14 firewall."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "Input JSON array, JSONL, or NMRexp CSV file (UTF-8 or GB18030). "
            "CSV rows must additionally include an 'inchikey14' or 'inchikey' column "
            "(raw Zenodo NMRexp CSVs carry SMILES/smiles_actual only and require external "
            "InChI/RDKit key derivation before firewalling)."
        ),
    )
    parser.add_argument(
        "--holdout-inchikeys",
        type=Path,
        default=None,
        help="TXT/JSON file of sealed Holdout C InChIKey-14 values to block (required unless --no-holdout)",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Explicitly acknowledge building a manifest without a Holdout C firewall",
    )
    parser.add_argument(
        "--source-license",
        type=str,
        default=None,
        help="Explicit license applied to input rows lacking a 'license' column (e.g. CC-BY-4.0)",
    )
    parser.add_argument("--output", type=Path, help="Output manifest JSON path")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline validation self-tests and exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.input is None or args.output is None:
        print("error: --input and --output are required unless --self-test is set", file=sys.stderr)
        return 2
    if args.holdout_inchikeys is not None and args.no_holdout:
        print(
            "error: --holdout-inchikeys and --no-holdout are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    if args.holdout_inchikeys is None and not args.no_holdout:
        print(
            "error: --holdout-inchikeys <path> is required to enforce the fail-closed "
            "leakage firewall (pass --no-holdout to explicitly acknowledge no holdout set)",
            file=sys.stderr,
        )
        return 2
    try:
        records = load_records(args.input, default_license=args.source_license)
        holdout = load_holdout_inchikeys(args.holdout_inchikeys)
        manifest = build_manifest(records, holdout)
    except (CorpusValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {args.output} ({manifest['record_count']} records, "
        f"sha256={manifest['manifest_sha256']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
