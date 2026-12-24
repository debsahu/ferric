#!/usr/bin/env python3
"""License-audited BMRB + wwPDB corpus manifest builder with ``HomologFirewall``
(BLOSUM62 affine-gap local alignment clustering) for Phase 34 (``T34.1``).

Provenance & Clean-Room Attribution:
    Original Python implementation using standard-library modules only.
    - Open data licenses accepted fail-closed:
        * BMRB: ``Public Domain`` (free access; citation requested)
        * wwPDB: ``CC0 1.0``
        * AlphaFold DB: ``CC-BY-4.0``
    - Pairwise homology checks use Smith-Waterman local alignment (Smith &
      Waterman, *J. Mol. Biol.* 1981, 147, 195-197) with Gotoh 3-state affine
      gaps (Gotoh, *J. Mol. Biol.* 1982, 162, 705-708; gap open ``-11``, gap
      extend ``-1``, length-``k`` gap penalty ``gap_open + k * gap_extend``)
      and the standard BLOSUM62 substitution matrix (Henikoff & Henikoff,
      *PNAS* 1992, 89, 10915-10919).
    - Linkage rule (MMseqs2/CD-HIT convention): two entries are linked in the
      union-find graph when ``identity >= max_seq_id`` (default ``0.25``) AND
      ``shorter_coverage >= min_shorter_coverage`` (default ``0.50``), where
      ``identity = matches / max(aligned_cols, 1)`` (aligned columns include
      matches, mismatches, and internal gaps — no terminal overhangs) and
      ``shorter_coverage = aligned_shorter_residues / min(len(a), len(b))``.

Scaling Note:
    The built-in pure-Python pairwise Smith-Waterman/Gotoh firewall runs in
    ``O(N^2 * L^2)`` time (``O(L)`` working memory per pair), which is exact and
    practical for small-to-medium validation corpora (e.g., ``N <= ~200``). For
    production-scale BMRB/wwPDB corpora (thousands of chains), pre-cluster with
    a k-mer-prefiltered external tool such as ``mmseqs easy-cluster`` or
    ``cd-hit`` and supply ``--external-clusters <tsv>`` (plus optional
    ``--external-cluster-tool`` / ``--external-cluster-version`` metadata).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import random
import sys
from typing import Dict, List, Optional, Set, Tuple

ALLOWED_LICENSES: Dict[str, Set[str]] = {
    "BMRB": {"Public Domain"},
    "wwPDB": {"CC0 1.0"},
    "AlphaFold DB": {"CC-BY-4.0"},
}

# Standard BLOSUM62 amino acid order (Henikoff & Henikoff, PNAS 1992).
BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
STANDARD_AA = set(BLOSUM62_ORDER)
AA_INDEX: Dict[str, int] = {aa: i for i, aa in enumerate(BLOSUM62_ORDER)}

BLOSUM62_MATRIX: Tuple[Tuple[int, ...], ...] = (
    #  A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    (  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0),  # A
    ( -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3),  # R
    ( -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3),  # N
    ( -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3),  # D
    (  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),  # C
    ( -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2),  # Q
    ( -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2),  # E
    (  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3),  # G
    ( -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3),  # H
    ( -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3),  # I
    ( -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1),  # L
    ( -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2),  # K
    ( -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1),  # M
    ( -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1),  # F
    ( -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2),  # P
    (  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2),  # S
    (  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0),  # T
    ( -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3),  # W
    ( -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1),  # Y
    (  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4),  # V
)

DEFAULT_GAP_OPEN = -11
DEFAULT_GAP_EXTEND = -1
DEFAULT_MAX_SEQ_ID = 0.25
DEFAULT_MIN_SHORTER_COVERAGE = 0.50
DEFAULT_MIN_LENGTH = 25

_NEG_INF = -10**9


@dataclass(frozen=True)
class LocalAlignmentResult:
    """Summary metrics for an optimal BLOSUM62 affine-gap Smith-Waterman alignment."""

    score: int
    matches: int
    aligned_cols: int
    aligned_a: int
    aligned_b: int
    identity: float
    shorter_coverage: float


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


def local_sequence_alignment(
    seq_a: str,
    seq_b: str,
    gap_open: int = DEFAULT_GAP_OPEN,
    gap_extend: int = DEFAULT_GAP_EXTEND,
) -> LocalAlignmentResult:
    """BLOSUM62 Smith-Waterman local alignment with Gotoh 3-state affine gaps.

    Uses ``gap_open`` (default ``-11``) and ``gap_extend`` (default ``-1``) with
    BLAST/Gotoh length-``k`` gap penalty ``gap_open + k * gap_extend`` (first gap
    residue incurs ``gap_open + gap_extend = -12``, each extension ``-1``).

    Runs in ``O(len(seq_a) * len(seq_b))`` time and ``O(min(len(seq_a), len(seq_b)))``
    memory by tracking ``(score, matches, aligned_cols, aligned_a, aligned_b)``
    directly along rolling DP rows.
    """
    if gap_open >= 0 or gap_extend >= 0:
        raise ValueError(
            f"gap_open and gap_extend must be negative, got {gap_open}, {gap_extend}"
        )
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return LocalAlignmentResult(0, 0, 0, 0, 0, 0.0, 0.0)

    # Keep the shorter sequence along the inner loop for lower memory usage.
    swapped = False
    if m > n:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n
        swapped = True

    idx_a = [AA_INDEX[ch] for ch in seq_a]
    idx_b = [AA_INDEX[ch] for ch in seq_b]
    open_ext = gap_open + gap_extend
    ext = gap_extend

    # Rolling rows for M (match/mismatch), E (gap in seq_a), F (gap in seq_b).
    size = m + 1
    prev_m_s = [0] * size
    prev_m_k = [0] * size  # matches
    prev_m_l = [0] * size  # aligned_cols
    prev_m_a = [0] * size  # aligned residues in seq_a
    prev_m_b = [0] * size  # aligned residues in seq_b

    prev_e_s = [_NEG_INF] * size
    prev_e_k = [0] * size
    prev_e_l = [0] * size
    prev_e_a = [0] * size
    prev_e_b = [0] * size

    prev_f_s = [_NEG_INF] * size
    prev_f_k = [0] * size
    prev_f_l = [0] * size
    prev_f_a = [0] * size
    prev_f_b = [0] * size

    best_s = 0
    best_k = 0
    best_l = 0
    best_a = 0
    best_b = 0

    for i in range(1, n + 1):
        ai = idx_a[i - 1]
        sub_row = BLOSUM62_MATRIX[ai]

        cur_m_s = [0] * size
        cur_m_k = [0] * size
        cur_m_l = [0] * size
        cur_m_a = [0] * size
        cur_m_b = [0] * size

        cur_e_s = [_NEG_INF] * size
        cur_e_k = [0] * size
        cur_e_l = [0] * size
        cur_e_a = [0] * size
        cur_e_b = [0] * size

        cur_f_s = [_NEG_INF] * size
        cur_f_k = [0] * size
        cur_f_l = [0] * size
        cur_f_a = [0] * size
        cur_f_b = [0] * size

        for j in range(1, size):
            bj = idx_b[j - 1]
            jm1 = j - 1

            # F[i][j]: gap in seq_b (vertical move consuming seq_a[i-1]).
            f_open_s = prev_m_s[j] + open_ext
            f_ext_s = prev_f_s[j] + ext
            if f_open_s >= f_ext_s:
                fs = f_open_s
                fk = prev_m_k[j]
                fl = prev_m_l[j] + 1
                fa = prev_m_a[j] + 1
                fb = prev_m_b[j]
            else:
                fs = f_ext_s
                fk = prev_f_k[j]
                fl = prev_f_l[j] + 1
                fa = prev_f_a[j] + 1
                fb = prev_f_b[j]
            cur_f_s[j] = fs
            cur_f_k[j] = fk
            cur_f_l[j] = fl
            cur_f_a[j] = fa
            cur_f_b[j] = fb

            # E[i][j]: gap in seq_a (horizontal move consuming seq_b[j-1]).
            e_open_s = cur_m_s[jm1] + open_ext
            e_ext_s = cur_e_s[jm1] + ext
            if e_open_s >= e_ext_s:
                es = e_open_s
                ek = cur_m_k[jm1]
                el = cur_m_l[jm1] + 1
                ea = cur_m_a[jm1]
                eb = cur_m_b[jm1] + 1
            else:
                es = e_ext_s
                ek = cur_e_k[jm1]
                el = cur_e_l[jm1] + 1
                ea = cur_e_a[jm1]
                eb = cur_e_b[jm1] + 1
            cur_e_s[j] = es
            cur_e_k[j] = ek
            cur_e_l[j] = el
            cur_e_a[j] = ea
            cur_e_b[j] = eb

            # M[i][j]: match/mismatch ending at (seq_a[i-1], seq_b[j-1]).
            ps = prev_m_s[jm1]
            pk = prev_m_k[jm1]
            pl = prev_m_l[jm1]
            pa = prev_m_a[jm1]
            pb = prev_m_b[jm1]

            pe_s = prev_e_s[jm1]
            if pe_s > ps or (pe_s == ps and prev_e_k[jm1] > pk):
                ps = pe_s
                pk = prev_e_k[jm1]
                pl = prev_e_l[jm1]
                pa = prev_e_a[jm1]
                pb = prev_e_b[jm1]

            pf_s = prev_f_s[jm1]
            if pf_s > ps or (pf_s == ps and prev_f_k[jm1] > pk):
                ps = pf_s
                pk = prev_f_k[jm1]
                pl = prev_f_l[jm1]
                pa = prev_f_a[jm1]
                pb = prev_f_b[jm1]

            ms = ps + sub_row[bj]
            if ms > 0:
                is_eq = 1 if ai == bj else 0
                mk = pk + is_eq
                ml = pl + 1
                ma = pa + 1
                mb = pb + 1
                cur_m_s[j] = ms
                cur_m_k[j] = mk
                cur_m_l[j] = ml
                cur_m_a[j] = ma
                cur_m_b[j] = mb
                if (
                    ms > best_s
                    or (ms == best_s and mk > best_k)
                    or (ms == best_s and mk == best_k and ml < best_l)
                ):
                    best_s = ms
                    best_k = mk
                    best_l = ml
                    best_a = ma
                    best_b = mb

        prev_m_s, prev_m_k, prev_m_l, prev_m_a, prev_m_b = (
            cur_m_s,
            cur_m_k,
            cur_m_l,
            cur_m_a,
            cur_m_b,
        )
        prev_e_s, prev_e_k, prev_e_l, prev_e_a, prev_e_b = (
            cur_e_s,
            cur_e_k,
            cur_e_l,
            cur_e_a,
            cur_e_b,
        )
        prev_f_s, prev_f_k, prev_f_l, prev_f_a, prev_f_b = (
            cur_f_s,
            cur_f_k,
            cur_f_l,
            cur_f_a,
            cur_f_b,
        )

    if swapped:
        aligned_a, aligned_b = best_b, best_a
        len_a, len_b = m, n
    else:
        aligned_a, aligned_b = best_a, best_b
        len_a, len_b = n, m

    if best_l == 0:
        return LocalAlignmentResult(0, 0, 0, 0, 0, 0.0, 0.0)

    if len_a < len_b:
        aligned_shorter = aligned_a
    elif len_b < len_a:
        aligned_shorter = aligned_b
    else:
        aligned_shorter = min(aligned_a, aligned_b)

    identity = best_k / float(max(best_l, 1))
    shorter_coverage = aligned_shorter / float(min(len_a, len_b))
    return LocalAlignmentResult(
        score=best_s,
        matches=best_k,
        aligned_cols=best_l,
        aligned_a=aligned_a,
        aligned_b=aligned_b,
        identity=identity,
        shorter_coverage=shorter_coverage,
    )


def pair_is_homolog(
    aln: LocalAlignmentResult,
    max_seq_id: float = DEFAULT_MAX_SEQ_ID,
    min_shorter_coverage: float = DEFAULT_MIN_SHORTER_COVERAGE,
) -> bool:
    """MMseqs2/CD-HIT style local-alignment homolog link predicate."""
    return aln.identity >= max_seq_id and aln.shorter_coverage >= min_shorter_coverage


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


def load_external_clusters(
    tsv_path: str,
    entry_ids: List[str],
    tool_override: Optional[str] = None,
    version_override: Optional[str] = None,
) -> Tuple[Dict[int, List[int]], Dict[str, str]]:
    """Load external ``mmseqs easy-cluster`` / ``cd-hit`` 2-column TSV assignments.

    Expected format: ``<rep_or_cluster_id>\\t<member_entry_id>``. Blank lines and
    ``#`` comment lines are skipped; optional ``# tool=...`` / ``# version=...``
    headers are captured in the returned metadata dictionary. Fails closed if any
    entry in ``entry_ids`` is absent from the cluster file.
    """
    id_to_idx = {eid: idx for idx, eid in enumerate(entry_ids)}
    rep_to_members: Dict[str, List[int]] = {}
    covered: Set[str] = set()
    tool = ""
    version = ""
    hasher = hashlib.sha256()

    with open(tsv_path, "r", encoding="utf-8") as fh:
        raw_bytes = fh.read()
    hasher.update(raw_bytes.encode("utf-8"))

    first_data_seen = False
    for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            for token in body.split():
                if token.startswith("tool=") and not tool:
                    tool = token.split("=", 1)[1].strip()
                elif token.startswith("version=") and not version:
                    version = token.split("=", 1)[1].strip()
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(
                f"external cluster TSV line {line_no} must have at least 2 tab-separated columns"
            )
        rep_id = parts[0].strip()
        member_id = parts[1].strip()
        if not first_data_seen and (
            rep_id.lower() in {"rep", "rep_id", "representative", "cluster", "cluster_id"}
            and member_id.lower() in {"member", "member_id", "entry", "entry_id", "seq_id"}
        ):
            first_data_seen = True
            continue
        first_data_seen = True
        idx = id_to_idx.get(member_id)
        if idx is None:
            continue
        if member_id in covered:
            raise ValueError(
                f"external cluster TSV line {line_no} lists duplicate entry_id {member_id!r}"
            )
        covered.add(member_id)
        rep_to_members.setdefault(rep_id, []).append(idx)

    missing = sorted(set(entry_ids) - covered)
    if missing:
        raise ValueError(
            f"external cluster TSV is missing {len(missing)} manifest entries "
            f"(first: {missing[0]!r})"
        )

    uf = _UnionFind(len(entry_ids))
    for members in rep_to_members.values():
        first = members[0]
        for other in members[1:]:
            uf.union(first, other)

    clusters: Dict[int, List[int]] = {}
    for idx in range(len(entry_ids)):
        clusters.setdefault(uf.find(idx), []).append(idx)

    meta = {
        "tool": (tool_override or tool or "external-tsv").strip(),
        "version": (version_override or version or "unspecified").strip(),
        "clusters_sha256": hasher.hexdigest(),
    }
    return clusters, meta


def cluster_homologs(
    entries: List[Dict[str, str]],
    max_seq_id: float = DEFAULT_MAX_SEQ_ID,
    min_shorter_coverage: float = DEFAULT_MIN_SHORTER_COVERAGE,
    gap_open: int = DEFAULT_GAP_OPEN,
    gap_extend: int = DEFAULT_GAP_EXTEND,
    alignment_cache: Optional[Dict[Tuple[int, int], LocalAlignmentResult]] = None,
) -> Dict[int, List[int]]:
    """Cluster entries via BLOSUM62 affine-gap Smith-Waterman local alignment.

    Links entries ``i`` and ``j`` into the same union-find component whenever
    ``identity >= max_seq_id`` AND ``shorter_coverage >= min_shorter_coverage``.

    Complexity: ``O(N^2 * L^2)`` pure-Python pairwise DP. For large corpora,
    pass external k-mer-prefiltered clusters via ``--external-clusters``.
    """
    n = len(entries)
    uf = _UnionFind(n)
    for i in range(n):
        seq_i = entries[i]["sequence"]
        for j in range(i + 1, n):
            seq_j = entries[j]["sequence"]
            if seq_i == seq_j:
                uf.union(i, j)
                continue
            key = (i, j)
            if alignment_cache is not None and key in alignment_cache:
                aln = alignment_cache[key]
            else:
                aln = local_sequence_alignment(
                    seq_i, seq_j, gap_open=gap_open, gap_extend=gap_extend
                )
                if alignment_cache is not None:
                    alignment_cache[key] = aln
            if pair_is_homolog(aln, max_seq_id=max_seq_id, min_shorter_coverage=min_shorter_coverage):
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
    max_seq_id: float = DEFAULT_MAX_SEQ_ID,
    min_shorter_coverage: float = DEFAULT_MIN_SHORTER_COVERAGE,
    gap_open: int = DEFAULT_GAP_OPEN,
    gap_extend: int = DEFAULT_GAP_EXTEND,
    alignment_cache: Optional[Dict[Tuple[int, int], LocalAlignmentResult]] = None,
) -> Tuple[float, float]:
    """Verify no cross-split pair violates ``(identity >= max_seq_id and shorter_coverage >= min_shorter_coverage)``.

    Returns ``(max_covered_identity, max_shorter_coverage)`` where
    ``max_covered_identity`` is the maximum local identity among cross-split
    pairs meeting ``shorter_coverage >= min_shorter_coverage``.
    """
    max_covered_id = 0.0
    max_cov = 0.0
    n = len(entries)
    for i in range(n):
        ei = entries[i]
        si = split_map[ei["entry_id"]]
        for j in range(i + 1, n):
            ej = entries[j]
            sj = split_map[ej["entry_id"]]
            if si == sj:
                continue
            if ei["sequence"] == ej["sequence"]:
                raise AssertionError(
                    f"HomologFirewall violation: identical sequences across splits: "
                    f"{ei['entry_id']} ({si}) vs {ej['entry_id']} ({sj})"
                )
            key = (i, j)
            if alignment_cache is not None and key in alignment_cache:
                aln = alignment_cache[key]
            else:
                aln = local_sequence_alignment(
                    ei["sequence"], ej["sequence"], gap_open=gap_open, gap_extend=gap_extend
                )
                if alignment_cache is not None:
                    alignment_cache[key] = aln
            if aln.shorter_coverage > max_cov:
                max_cov = aln.shorter_coverage
            if aln.shorter_coverage >= min_shorter_coverage and aln.identity > max_covered_id:
                max_covered_id = aln.identity
            if pair_is_homolog(aln, max_seq_id=max_seq_id, min_shorter_coverage=min_shorter_coverage):
                raise AssertionError(
                    f"HomologFirewall violation: {ei['entry_id']} ({si}) vs "
                    f"{ej['entry_id']} ({sj}) identity={aln.identity:.4f} >= {max_seq_id:.4f} "
                    f"and shorter_coverage={aln.shorter_coverage:.4f} >= {min_shorter_coverage:.4f}"
                )
    return max_covered_id, max_cov


def audit_cluster_split_integrity(
    entries: List[Dict[str, str]],
    cluster_id_map: Dict[str, int],
    split_map: Dict[str, str],
) -> None:
    """Verify every cluster resides entirely inside a single split."""
    cluster_split: Dict[int, str] = {}
    for e in entries:
        eid = e["entry_id"]
        cid = cluster_id_map[eid]
        sp = split_map[eid]
        prev = cluster_split.get(cid)
        if prev is None:
            cluster_split[cid] = sp
        elif prev != sp:
            raise AssertionError(
                f"cluster {cid} split across {prev!r} and {sp!r} (entry {eid!r})"
            )


def build_corpus_manifest(
    raw_entries: List[Dict[str, str]],
    max_seq_id: float = DEFAULT_MAX_SEQ_ID,
    min_shorter_coverage: float = DEFAULT_MIN_SHORTER_COVERAGE,
    gap_open: int = DEFAULT_GAP_OPEN,
    gap_extend: int = DEFAULT_GAP_EXTEND,
    val_fraction: float = 0.15,
    holdout_fraction: float = 0.15,
    min_length: int = DEFAULT_MIN_LENGTH,
    external_clusters_tsv: Optional[str] = None,
    external_cluster_tool: Optional[str] = None,
    external_cluster_version: Optional[str] = None,
) -> Dict[str, object]:
    if not (0.0 < max_seq_id <= 1.0):
        raise ValueError(f"max_seq_id must be in (0, 1], got {max_seq_id}")
    if not (0.0 < min_shorter_coverage <= 1.0):
        raise ValueError(
            f"min_shorter_coverage must be in (0, 1], got {min_shorter_coverage}"
        )
    if gap_open >= 0 or gap_extend >= 0:
        raise ValueError(
            f"gap_open and gap_extend must be negative, got {gap_open}, {gap_extend}"
        )
    if min_length < 0:
        raise ValueError(f"min_length must be >= 0, got {min_length}")

    normalized: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    excluded_short_entries = 0
    for raw in raw_entries:
        validate_entry_license(raw)
        eid = str(raw["entry_id"]).strip()
        if not eid:
            raise ValueError("entry_id must be non-empty")
        if eid in seen_ids:
            raise ValueError(f"duplicate entry_id {eid!r}")
        seen_ids.add(eid)
        seq = clean_sequence(raw["sequence"])
        if min_length > 0 and len(seq) < min_length:
            excluded_short_entries += 1
            continue
        normalized.append(
            {
                "entry_id": eid,
                "source": str(raw["source"]).strip(),
                "license": str(raw["license"]).strip(),
                "bmrb_id": str(raw.get("bmrb_id", "")),
                "pdb_id": str(raw.get("pdb_id", "")),
                "sequence": seq,
            }
        )
    normalized.sort(key=lambda e: e["entry_id"])

    external_meta: Optional[Dict[str, str]] = None
    max_cross_id: Optional[float]
    max_cross_cov: Optional[float]
    if external_clusters_tsv is not None:
        entry_ids = [e["entry_id"] for e in normalized]
        clusters, external_meta = load_external_clusters(
            external_clusters_tsv,
            entry_ids,
            tool_override=external_cluster_tool,
            version_override=external_cluster_version,
        )
        split_map, cluster_id_map = assign_splits(
            normalized,
            clusters,
            val_fraction=val_fraction,
            holdout_fraction=holdout_fraction,
        )
        audit_cluster_split_integrity(normalized, cluster_id_map, split_map)
        clustering_method = "external_tsv"
        audit_mode = "external_cluster_integrity"
        max_cross_id = None
        max_cross_cov = None
    else:
        alignment_cache: Dict[Tuple[int, int], LocalAlignmentResult] = {}
        clusters = cluster_homologs(
            normalized,
            max_seq_id=max_seq_id,
            min_shorter_coverage=min_shorter_coverage,
            gap_open=gap_open,
            gap_extend=gap_extend,
            alignment_cache=alignment_cache,
        )
        split_map, cluster_id_map = assign_splits(
            normalized,
            clusters,
            val_fraction=val_fraction,
            holdout_fraction=holdout_fraction,
        )
        max_cross_id, max_cross_cov = audit_cross_split_leakage(
            normalized,
            split_map,
            max_seq_id=max_seq_id,
            min_shorter_coverage=min_shorter_coverage,
            gap_open=gap_open,
            gap_extend=gap_extend,
            alignment_cache=alignment_cache,
        )
        clustering_method = "internal_blosum62_sw_gotoh"
        audit_mode = "pairwise_blosum62_sw_gotoh"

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
    manifest: Dict[str, object] = {
        "schema_version": "P34-CORPUS-MANIFEST-V2",
        "clustering_method": clustering_method,
        "alignment_matrix": "BLOSUM62",
        "gap_open": gap_open,
        "gap_extend": gap_extend,
        "max_seq_id": max_seq_id,
        "min_shorter_coverage": min_shorter_coverage,
        "min_length": min_length,
        "excluded_short_entries": excluded_short_entries,
        "audit_mode": audit_mode,
        "num_entries": len(records),
        "num_clusters": len(clusters),
        "split_counts": counts,
        "max_cross_split_identity": None if max_cross_id is None else round(max_cross_id, 6),
        "max_cross_split_shorter_coverage": (
            None if max_cross_cov is None else round(max_cross_cov, 6)
        ),
        "manifest_sha256": hashlib.sha256(canonical_body.encode("utf-8")).hexdigest(),
        "entries": records,
    }
    if external_meta is not None:
        manifest["external_cluster_tool"] = external_meta["tool"]
        manifest["external_cluster_version"] = external_meta["version"]
        manifest["external_clusters_sha256"] = external_meta["clusters_sha256"]
    return manifest


def _random_seq(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(BLOSUM62_ORDER) for _ in range(length))


def _make_self_test_entries() -> List[Dict[str, str]]:
    rng = random.Random(20260401)
    # Two classic homolog pairs plus four distinct low-identity random families.
    fam_a1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQH"
    fam_a2 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTFGQH"
    fam_b1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    fam_b2 = "MQIFVKTLTGKTITLEVESSDTIDNVKSKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    return [
        {"entry_id": "BMRB_A1", "source": "BMRB", "license": "Public Domain", "bmrb_id": "1", "pdb_id": "1AAA", "sequence": fam_a1},
        {"entry_id": "BMRB_A2", "source": "BMRB", "license": "Public Domain", "bmrb_id": "2", "pdb_id": "1AAB", "sequence": fam_a2},
        {"entry_id": "PDB_B1", "source": "wwPDB", "license": "CC0 1.0", "bmrb_id": "3", "pdb_id": "1UBQ", "sequence": fam_b1},
        {"entry_id": "AF_B2", "source": "AlphaFold DB", "license": "CC-BY-4.0", "bmrb_id": "4", "pdb_id": "AF-B2", "sequence": fam_b2},
        {"entry_id": "BMRB_C", "source": "BMRB", "license": "Public Domain", "bmrb_id": "5", "pdb_id": "1CCC", "sequence": _random_seq(rng, 80)},
        {"entry_id": "BMRB_D", "source": "BMRB", "license": "Public Domain", "bmrb_id": "6", "pdb_id": "1DDD", "sequence": _random_seq(rng, 80)},
        {"entry_id": "BMRB_E", "source": "BMRB", "license": "Public Domain", "bmrb_id": "7", "pdb_id": "1EEE", "sequence": _random_seq(rng, 80)},
        {"entry_id": "BMRB_F", "source": "BMRB", "license": "Public Domain", "bmrb_id": "8", "pdb_id": "1FFF", "sequence": _random_seq(rng, 80)},
    ]


def run_self_test() -> int:
    # Verify BLOSUM62 dimensions and exact symmetry.
    assert len(BLOSUM62_MATRIX) == 20
    for i, row in enumerate(BLOSUM62_MATRIX):
        assert len(row) == 20
        for j, val in enumerate(row):
            assert val == BLOSUM62_MATRIX[j][i], f"BLOSUM62 asymmetry at ({i}, {j})"

    # Base corpus clustering, determinism, and license audit.
    entries = _make_self_test_entries()
    manifest = build_corpus_manifest(
        entries,
        max_seq_id=DEFAULT_MAX_SEQ_ID,
        min_shorter_coverage=DEFAULT_MIN_SHORTER_COVERAGE,
        val_fraction=0.2,
        holdout_fraction=0.2,
    )
    by_id = {e["entry_id"]: e for e in manifest["entries"]}  # type: ignore[index]
    assert by_id["BMRB_A1"]["cluster_id"] == by_id["BMRB_A2"]["cluster_id"]
    assert by_id["BMRB_A1"]["split"] == by_id["BMRB_A2"]["split"]
    assert by_id["PDB_B1"]["cluster_id"] == by_id["AF_B2"]["cluster_id"]
    assert by_id["PDB_B1"]["split"] == by_id["AF_B2"]["split"]
    assert manifest["max_cross_split_identity"] < 0.25  # type: ignore[operator]
    assert manifest["split_counts"]["train"] >= 1  # type: ignore[index]
    assert manifest["split_counts"]["val"] >= 1  # type: ignore[index]
    assert manifest["split_counts"]["cold_holdout"] >= 1  # type: ignore[index]

    manifest2 = build_corpus_manifest(
        list(reversed(entries)),
        max_seq_id=DEFAULT_MAX_SEQ_ID,
        min_shorter_coverage=DEFAULT_MIN_SHORTER_COVERAGE,
        val_fraction=0.2,
        holdout_fraction=0.2,
    )
    assert manifest["manifest_sha256"] == manifest2["manifest_sha256"]

    bad_entries = entries + [
        {"entry_id": "BAD_LIC", "source": "CommercialDB", "license": "Proprietary", "sequence": "ACDEFGHIKL"}
    ]
    try:
        build_corpus_manifest(bad_entries, max_seq_id=DEFAULT_MAX_SEQ_ID)
        raise AssertionError("disallowed license must be rejected")
    except ValueError:
        pass

    # Reviewer case 1: identical 60-aa domain embedded inside a 500-aa parent protein.
    rng_dom = random.Random(34001)
    domain_60 = _random_seq(rng_dom, 60)
    parent_500 = _random_seq(rng_dom, 210) + domain_60 + _random_seq(rng_dom, 230)
    assert len(parent_500) == 500
    aln_dom = local_sequence_alignment(domain_60, parent_500)
    assert aln_dom.identity == 1.0, f"expected domain identity=1.0, got {aln_dom}"
    assert aln_dom.shorter_coverage == 1.0, f"expected domain cov=1.0, got {aln_dom}"
    case1_entries = [
        {"entry_id": "DOMAIN_60", "source": "BMRB", "license": "Public Domain", "sequence": domain_60},
        {"entry_id": "PARENT_500", "source": "wwPDB", "license": "CC0 1.0", "sequence": parent_500},
        {"entry_id": "DECOY_1", "source": "BMRB", "license": "Public Domain", "sequence": _random_seq(rng_dom, 100)},
        {"entry_id": "DECOY_2", "source": "BMRB", "license": "Public Domain", "sequence": _random_seq(rng_dom, 100)},
    ]
    case1 = build_corpus_manifest(case1_entries, val_fraction=0.33, holdout_fraction=0.33)
    c1_by_id = {e["entry_id"]: e for e in case1["entries"]}  # type: ignore[index]
    assert c1_by_id["DOMAIN_60"]["cluster_id"] == c1_by_id["PARENT_500"]["cluster_id"]
    assert c1_by_id["DOMAIN_60"]["split"] == c1_by_id["PARENT_500"]["split"]

    # Reviewer case 2: full 76-aa Ubiquitin vs a 200-aa fusion construct containing Ubiquitin.
    ubq_76 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    assert len(ubq_76) == 76
    rng_fus = random.Random(34002)
    fusion_200 = _random_seq(rng_fus, 54) + ubq_76 + _random_seq(rng_fus, 70)
    assert len(fusion_200) == 200
    aln_ubq = local_sequence_alignment(ubq_76, fusion_200)
    assert aln_ubq.identity == 1.0, f"expected ubq identity=1.0, got {aln_ubq}"
    assert aln_ubq.shorter_coverage == 1.0, f"expected ubq cov=1.0, got {aln_ubq}"
    case2_entries = [
        {"entry_id": "UBQ_76", "source": "wwPDB", "license": "CC0 1.0", "sequence": ubq_76},
        {"entry_id": "FUSION_200", "source": "BMRB", "license": "Public Domain", "sequence": fusion_200},
        {"entry_id": "DECOY_A", "source": "BMRB", "license": "Public Domain", "sequence": _random_seq(rng_fus, 100)},
        {"entry_id": "DECOY_B", "source": "BMRB", "license": "Public Domain", "sequence": _random_seq(rng_fus, 100)},
    ]
    case2 = build_corpus_manifest(case2_entries, val_fraction=0.33, holdout_fraction=0.33)
    c2_by_id = {e["entry_id"]: e for e in case2["entries"]}  # type: ignore[index]
    assert c2_by_id["UBQ_76"]["cluster_id"] == c2_by_id["FUSION_200"]["cluster_id"]
    assert c2_by_id["UBQ_76"]["split"] == c2_by_id["FUSION_200"]["split"]

    # Reviewer case 3: 12 deterministic random unrelated 100-mers must NOT over-cluster.
    rng_rand = random.Random(34003)
    rand_entries = [
        {
            "entry_id": f"RAND_{i:02d}",
            "source": "BMRB",
            "license": "Public Domain",
            "sequence": _random_seq(rng_rand, 100),
        }
        for i in range(12)
    ]
    spurious_links = 0
    for i in range(len(rand_entries)):
        for j in range(i + 1, len(rand_entries)):
            aln_ij = local_sequence_alignment(
                rand_entries[i]["sequence"], rand_entries[j]["sequence"]
            )
            if pair_is_homolog(aln_ij, DEFAULT_MAX_SEQ_ID, DEFAULT_MIN_SHORTER_COVERAGE):
                spurious_links += 1
    case3 = build_corpus_manifest(rand_entries)
    n_rand_clusters = int(case3["num_clusters"])  # type: ignore[arg-type]
    assert spurious_links == 0, f"expected 0 spurious links, got {spurious_links}"
    assert n_rand_clusters >= 10, f"expected >= 10 clusters, got {n_rand_clusters}"

    # Verify ultra-short peptides (< min_length=25) are excluded before clustering so they
    # cannot spuriously bridge unrelated long proteins.
    short_entries = entries + [
        {
            "entry_id": "PEPTIDE_8MER",
            "source": "BMRB",
            "license": "Public Domain",
            "sequence": "ACDEFGHI",
        }
    ]
    short_filtered = build_corpus_manifest(
        short_entries,
        max_seq_id=DEFAULT_MAX_SEQ_ID,
        min_shorter_coverage=DEFAULT_MIN_SHORTER_COVERAGE,
        val_fraction=0.2,
        holdout_fraction=0.2,
    )
    assert short_filtered["excluded_short_entries"] == 1
    assert short_filtered["min_length"] == DEFAULT_MIN_LENGTH
    assert short_filtered["num_entries"] == len(entries)
    assert short_filtered["manifest_sha256"] == manifest["manifest_sha256"]

    # Verify symmetry on a gapped non-identical pair.
    seq_x = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLED"
    seq_y = "GGMQIFVKTLTGKTIAAALEVEPSDTIENVKAKIQDGIPPDQQRLIFAGKQY"
    aln_xy = local_sequence_alignment(seq_x, seq_y)
    aln_yx = local_sequence_alignment(seq_y, seq_x)
    assert aln_xy.score == aln_yx.score
    assert aln_xy.matches == aln_yx.matches
    assert aln_xy.aligned_cols == aln_yx.aligned_cols
    assert abs(aln_xy.identity - aln_yx.identity) < 1e-12
    assert abs(aln_xy.shorter_coverage - aln_yx.shorter_coverage) < 1e-12

    print(
        "build_p34_bmrb_corpus.py --self-test PASSED "
        f"(base_clusters={manifest['num_clusters']}, "
        f"base_max_cross_id={manifest['max_cross_split_identity']}, "
        f"case1_domain_60_in_500=clustered(id={aln_dom.identity:.2f},cov={aln_dom.shorter_coverage:.2f}), "
        f"case2_ubq_76_in_200=clustered(id={aln_ubq.identity:.2f},cov={aln_ubq.shorter_coverage:.2f}), "
        f"case3_random12_clusters={n_rand_clusters}/12, spurious_links={spurious_links}, "
        f"excluded_short={short_filtered['excluded_short_entries']})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Scaling: built-in pure-Python BLOSUM62 affine-gap Smith-Waterman/Gotoh "
            "firewall is O(N^2 * L^2). For large corpora (thousands of proteins), "
            "run k-mer-prefiltered mmseqs easy-cluster or cd-hit externally and pass "
            "--external-clusters <tsv>."
        ),
    )
    parser.add_argument("--input", help="Input JSON list of candidate BMRB/wwPDB/AF entries")
    parser.add_argument("--output", help="Output corpus manifest JSON path")
    parser.add_argument(
        "--max-seq-id",
        type=float,
        default=DEFAULT_MAX_SEQ_ID,
        help="Link pairs with local identity >= MAX_SEQ_ID and shorter_coverage >= MIN_SHORTER_COVERAGE (default: 0.25)",
    )
    parser.add_argument(
        "--min-shorter-coverage",
        type=float,
        default=DEFAULT_MIN_SHORTER_COVERAGE,
        help="Minimum fraction of the shorter sequence covered by the local alignment to link (default: 0.50)",
    )
    parser.add_argument(
        "--gap-open",
        type=int,
        default=DEFAULT_GAP_OPEN,
        help="Affine gap open penalty (negative integer, default: -11)",
    )
    parser.add_argument(
        "--gap-extend",
        type=int,
        default=DEFAULT_GAP_EXTEND,
        help="Affine gap extension penalty (negative integer, default: -1)",
    )
    parser.add_argument(
        "--external-clusters",
        help=(
            "Optional 2-column TSV (<rep_or_cluster_id>\\t<entry_id>) from external "
            "mmseqs easy-cluster or cd-hit; bypasses O(N^2*L^2) pairwise Python DP"
        ),
    )
    parser.add_argument(
        "--external-cluster-tool",
        help="Tool name to record in manifest metadata when --external-clusters is used (e.g. mmseqs2, cd-hit)",
    )
    parser.add_argument(
        "--external-cluster-version",
        help="Tool version string to record in manifest metadata when --external-clusters is used",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=DEFAULT_MIN_LENGTH,
        help="Exclude sequences shorter than MIN_LENGTH residues before clustering; 0 disables (default: 25)",
    )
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
        min_shorter_coverage=args.min_shorter_coverage,
        gap_open=args.gap_open,
        gap_extend=args.gap_extend,
        val_fraction=args.val_fraction,
        holdout_fraction=args.holdout_fraction,
        min_length=args.min_length,
        external_clusters_tsv=args.external_clusters,
        external_cluster_tool=args.external_cluster_tool,
        external_cluster_version=args.external_cluster_version,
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
