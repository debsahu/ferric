#!/usr/bin/env python3
"""License-audited BMRB + wwPDB corpus manifest builder with ``HomologFirewall``
(``<= 25%`` sequence-identity clustering) for Phase 34 (``T34.1``).

Provenance & Clean-Room Attribution:
    Original Python implementation using standard-library modules only.
    - Open data licenses accepted fail-closed:
        * BMRB: ``Public Domain`` (free access; citation requested)
        * wwPDB: ``CC0 1.0``
        * AlphaFold DB: ``CC-BY-4.0``
    - Pairwise identity checks use deterministic global Needleman-Wunsch alignment
      (Needleman & Wunsch, *J. Mol. Biol.* 1970, 48, 443-453) with standard global
      alignment-length denominator ``matches / aligned_length`` (same convention as
      ``needle``) and affine-free scoring (match=+2, mismatch=-1, gap=-1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Dict, List, Set, Tuple

ALLOWED_LICENSES: Dict[str, Set[str]] = {
    "BMRB": {"Public Domain"},
    "wwPDB": {"CC0 1.0"},
    "AlphaFold DB": {"CC-BY-4.0"},
}

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(seq: str) -> str:
    cleaned = "".join(ch for ch in seq.upper() if not ch.isspace())
    if not cleaned:
        raise ValueError("sequence must be non-empty")
    bad = sorted(set(cleaned) - STANDARD_AA)
    if bad:
        raise ValueError(f"unsupported amino-acid symbols in sequence: {bad}")
    return cleaned


def validate_entry_license(entry: Dict[str, str]) -> None:
    source = str(entry.get("source", "")).strip()
    lic = str(entry.get("license", "")).strip()
    allowed = ALLOWED_LICENSES.get(source)
    if allowed is None or lic not in allowed:
        raise ValueError(
            f"entry {entry.get('entry_id', '?')!r} rejected by license audit: "
            f"source={source!r}, license={lic!r}"
        )


def kmer_set(seq: str, k: int = 3) -> Set[str]:
    if len(seq) < k:
        return {seq}
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def global_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Exact Needleman-Wunsch global sequence identity (``matches / aligned_length``)."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return 0.0
    gap = -1
    # Track best alignment score, matched-residue count, and aligned column count.
    prev_score = [j * gap for j in range(m + 1)]
    prev_match = [0] * (m + 1)
    prev_len = list(range(m + 1))
    for i in range(1, n + 1):
        ca = seq_a[i - 1]
        cur_score = [i * gap] + [0] * m
        cur_match = [0] * (m + 1)
        cur_len = [i] + [0] * m
        for j in range(1, m + 1):
            cb = seq_b[j - 1]
            is_eq = 1 if ca == cb else 0
            diag_score = prev_score[j - 1] + (2 if is_eq else -1)
            diag_match = prev_match[j - 1] + is_eq
            diag_len = prev_len[j - 1] + 1
            up_score = prev_score[j] + gap
            up_match = prev_match[j]
            up_len = prev_len[j] + 1
            left_score = cur_score[j - 1] + gap
            left_match = cur_match[j - 1]
            left_len = cur_len[j - 1] + 1

            best_s = diag_score
            best_m = diag_match
            best_l = diag_len
            if up_score > best_s or (up_score == best_s and up_match > best_m):
                best_s = up_score
                best_m = up_match
                best_l = up_len
            if left_score > best_s or (left_score == best_s and left_match > best_m):
                best_s = left_score
                best_m = left_match
                best_l = left_len
            cur_score[j] = best_s
            cur_match[j] = best_m
            cur_len[j] = best_l
        prev_score = cur_score
        prev_match = cur_match
        prev_len = cur_len
    return prev_match[m] / float(max(1, prev_len[m]))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_homologs(
    entries: List[Dict[str, str]],
    max_seq_id: float = 0.25,
    kmer_k: int = 3,
) -> Dict[int, List[int]]:
    """Cluster entries into connected components where any pair with ``identity > max_seq_id``
    shares a cluster (conservative ``k``-mer index is used only for fast reporting while all
    pairs are audited against the exact global alignment identity threshold)."""
    n = len(entries)
    uf = _UnionFind(n)
    kmers = [kmer_set(e["sequence"], kmer_k) for e in entries]
    for i in range(n):
        seq_i = entries[i]["sequence"]
        for j in range(i + 1, n):
            seq_j = entries[j]["sequence"]
            # Fast-path exact match check; otherwise full global identity check so no
            # homolog pair can slip past a sparse k-mer filter.
            ident = 1.0 if seq_i == seq_j else global_sequence_identity(seq_i, seq_j)
            if ident > max_seq_id or (
                max_seq_id < 0.0 and bool(kmers[i] & kmers[j])
            ):
                uf.union(i, j)
    clusters: Dict[int, List[int]] = {}
    for idx in range(n):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)
    return clusters


def assign_splits(
    entries: List[Dict[str, str]],
    clusters: Dict[int, List[int]],
    val_fraction: float = 0.15,
    holdout_fraction: float = 0.15,
    salt: str = "ferric-p34-homolog-firewall-v1",
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Deterministically assign whole homolog clusters to ``train``, ``val``, or ``cold_holdout``."""
    ordered_clusters = sorted(
        clusters.values(),
        key=lambda idxs: min(entries[i]["entry_id"] for i in idxs),
    )
    split_map: Dict[str, str] = {}
    cluster_id_map: Dict[str, int] = {}
    n_clusters = len(ordered_clusters)
    if n_clusters == 0:
        return split_map, cluster_id_map

    # Hash-order clusters deterministically without cross-run randomness.
    def cluster_key(idxs: List[int]) -> str:
        members = ",".join(sorted(entries[i]["entry_id"] for i in idxs))
        return hashlib.sha256(f"{salt}:{members}".encode("utf-8")).hexdigest()

    ranked = sorted(enumerate(ordered_clusters), key=lambda pair: cluster_key(pair[1]))
    n_holdout = max(1, round(n_clusters * holdout_fraction)) if n_clusters >= 3 else 0
    n_val = max(1, round(n_clusters * val_fraction)) if n_clusters >= 3 else 0
    if n_holdout + n_val >= n_clusters:
        n_holdout = 1 if n_clusters >= 2 else 0
        n_val = 1 if n_clusters >= 3 else 0

    for rank, (cid, idxs) in enumerate(ranked):
        if rank < n_holdout:
            split = "cold_holdout"
        elif rank < n_holdout + n_val:
            split = "val"
        else:
            split = "train"
        for i in idxs:
            eid = entries[i]["entry_id"]
            split_map[eid] = split
            cluster_id_map[eid] = cid
    return split_map, cluster_id_map


def audit_cross_split_leakage(
    entries: List[Dict[str, str]],
    split_map: Dict[str, str],
    max_seq_id: float,
) -> float:
    """Verify every cross-split pair satisfies ``identity <= max_seq_id``."""
    max_cross_id = 0.0
    n = len(entries)
    for i in range(n):
        ei = entries[i]
        si = split_map[ei["entry_id"]]
        for j in range(i + 1, n):
            ej = entries[j]
            sj = split_map[ej["entry_id"]]
            if si == sj:
                continue
            ident = global_sequence_identity(ei["sequence"], ej["sequence"])
            if ident > max_cross_id:
                max_cross_id = ident
            if ident > max_seq_id:
                raise AssertionError(
                    f"HomologFirewall violation: {ei['entry_id']} ({si}) vs "
                    f"{ej['entry_id']} ({sj}) identity={ident:.4f} > {max_seq_id:.4f}"
                )
    return max_cross_id


def build_corpus_manifest(
    raw_entries: List[Dict[str, str]],
    max_seq_id: float = 0.25,
    val_fraction: float = 0.15,
    holdout_fraction: float = 0.15,
) -> Dict[str, object]:
    if not (0.0 < max_seq_id <= 1.0):
        raise ValueError(f"max_seq_id must be in (0, 1], got {max_seq_id}")
    normalized: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    for raw in raw_entries:
        validate_entry_license(raw)
        eid = str(raw["entry_id"]).strip()
        if not eid:
            raise ValueError("entry_id must be non-empty")
        if eid in seen_ids:
            raise ValueError(f"duplicate entry_id {eid!r}")
        seen_ids.add(eid)
        normalized.append(
            {
                "entry_id": eid,
                "source": str(raw["source"]).strip(),
                "license": str(raw["license"]).strip(),
                "bmrb_id": str(raw.get("bmrb_id", "")),
                "pdb_id": str(raw.get("pdb_id", "")),
                "sequence": clean_sequence(raw["sequence"]),
            }
        )
    normalized.sort(key=lambda e: e["entry_id"])
    clusters = cluster_homologs(normalized, max_seq_id=max_seq_id)
    split_map, cluster_id_map = assign_splits(
        normalized, clusters, val_fraction=val_fraction, holdout_fraction=holdout_fraction
    )
    max_cross_id = audit_cross_split_leakage(normalized, split_map, max_seq_id=max_seq_id)

    counts = {"train": 0, "val": 0, "cold_holdout": 0}
    records = []
    for e in normalized:
        sp = split_map[e["entry_id"]]
        counts[sp] += 1
        records.append(
            {
                "entry_id": e["entry_id"],
                "source": e["source"],
                "license": e["license"],
                "bmrb_id": e["bmrb_id"],
                "pdb_id": e["pdb_id"],
                "seq_len": len(e["sequence"]),
                "seq_sha256": hashlib.sha256(e["sequence"].encode("ascii")).hexdigest(),
                "cluster_id": cluster_id_map[e["entry_id"]],
                "split": sp,
            }
        )

    canonical_body = json.dumps(records, separators=(",", ":"), sort_keys=True)
    return {
        "schema_version": "P34-CORPUS-MANIFEST-V1",
        "max_seq_id": max_seq_id,
        "num_entries": len(records),
        "num_clusters": len(clusters),
        "split_counts": counts,
        "max_cross_split_identity": round(max_cross_id, 6),
        "manifest_sha256": hashlib.sha256(canonical_body.encode("utf-8")).hexdigest(),
        "entries": records,
    }


def _make_self_test_entries() -> List[Dict[str, str]]:
    # Two planted homolog pairs (>25% identity) plus four distinct low-identity families.
    fam_a1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQH"
    fam_a2 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTFGQH"
    fam_b1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    fam_b2 = "MQIFVKTLTGKTITLEVESSDTIDNVKSKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    fam_c = "ACDEFGHIKLMNPQRSTVWY"
    fam_d = "GGGGGGGGPPPPPPPWWWWW"
    fam_e = "DDDDDDDDEEEEEEEEKKKK"
    fam_f = "HHHHHHHHYYYYYYYYCCCC"
    return [
        {"entry_id": "BMRB_A1", "source": "BMRB", "license": "Public Domain", "bmrb_id": "1", "pdb_id": "1AAA", "sequence": fam_a1},
        {"entry_id": "BMRB_A2", "source": "BMRB", "license": "Public Domain", "bmrb_id": "2", "pdb_id": "1AAB", "sequence": fam_a2},
        {"entry_id": "PDB_B1", "source": "wwPDB", "license": "CC0 1.0", "bmrb_id": "3", "pdb_id": "1UBQ", "sequence": fam_b1},
        {"entry_id": "AF_B2", "source": "AlphaFold DB", "license": "CC-BY-4.0", "bmrb_id": "4", "pdb_id": "AF-B2", "sequence": fam_b2},
        {"entry_id": "BMRB_C", "source": "BMRB", "license": "Public Domain", "bmrb_id": "5", "pdb_id": "1CCC", "sequence": fam_c},
        {"entry_id": "BMRB_D", "source": "BMRB", "license": "Public Domain", "bmrb_id": "6", "pdb_id": "1DDD", "sequence": fam_d},
        {"entry_id": "BMRB_E", "source": "BMRB", "license": "Public Domain", "bmrb_id": "7", "pdb_id": "1EEE", "sequence": fam_e},
        {"entry_id": "BMRB_F", "source": "BMRB", "license": "Public Domain", "bmrb_id": "8", "pdb_id": "1FFF", "sequence": fam_f},
    ]


def run_self_test() -> int:
    entries = _make_self_test_entries()
    manifest = build_corpus_manifest(entries, max_seq_id=0.25, val_fraction=0.2, holdout_fraction=0.2)
    by_id = {e["entry_id"]: e for e in manifest["entries"]}  # type: ignore[index]

    # Homolog pairs MUST reside in identical clusters and splits.
    assert by_id["BMRB_A1"]["cluster_id"] == by_id["BMRB_A2"]["cluster_id"]
    assert by_id["BMRB_A1"]["split"] == by_id["BMRB_A2"]["split"]
    assert by_id["PDB_B1"]["cluster_id"] == by_id["AF_B2"]["cluster_id"]
    assert by_id["PDB_B1"]["split"] == by_id["AF_B2"]["split"]

    # Zero cross-split identity leakage.
    assert manifest["max_cross_split_identity"] <= 0.25  # type: ignore[operator]
    assert manifest["split_counts"]["train"] >= 1  # type: ignore[index]
    assert manifest["split_counts"]["val"] >= 1  # type: ignore[index]
    assert manifest["split_counts"]["cold_holdout"] >= 1  # type: ignore[index]

    # Determinism check.
    manifest2 = build_corpus_manifest(list(reversed(entries)), max_seq_id=0.25, val_fraction=0.2, holdout_fraction=0.2)
    assert manifest["manifest_sha256"] == manifest2["manifest_sha256"]

    # License audit must reject non-allowlisted entries fail-closed.
    bad_entries = entries + [
        {"entry_id": "BAD_LIC", "source": "CommercialDB", "license": "Proprietary", "sequence": "ACDEFGHIKL"}
    ]
    try:
        build_corpus_manifest(bad_entries, max_seq_id=0.25)
        raise AssertionError("disallowed license must be rejected")
    except ValueError:
        pass

    print(
        "build_p34_bmrb_corpus.py --self-test PASSED "
        f"(entries={manifest['num_entries']}, clusters={manifest['num_clusters']}, "
        f"max_cross_split_id={manifest['max_cross_split_identity']}, "
        f"splits={manifest['split_counts']})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Input JSON list of candidate BMRB/wwPDB/AF entries")
    parser.add_argument("--output", help="Output corpus manifest JSON path")
    parser.add_argument("--max-seq-id", type=float, default=0.25)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--holdout-fraction", type=float, default=0.15)
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.input:
        parser.error("--input is required unless --self-test is set")

    with open(args.input, "r", encoding="utf-8") as fh:
        raw_entries = json.load(fh)
    manifest = build_corpus_manifest(
        raw_entries,
        max_seq_id=args.max_seq_id,
        val_fraction=args.val_fraction,
        holdout_fraction=args.holdout_fraction,
    )
    out_text = json.dumps(manifest, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(out_text)
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
