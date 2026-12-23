#!/usr/bin/env python3
"""Atomic file-bus handoff and watcher helper for FERRIC Gemini <-> Claude reviews.

Provenance: Original clean-room developer workflow utility (MIT License).
Zero third-party dependencies (Python 3.9+ stdlib only).

Protocol (default directory: data/private/review_bus/<slice>/, git-ignored):
- Gemini -> Claude: HANDOFF_R<N>.md (written to .tmp.<pid>, fsynced, os.replace)
  Line 1:
    <!-- GEMINI-HANDOFF-READY <slice>-r<N> head=<sha40> diff_sha1=<sha40> base=<base> worktree=<abs_path> -->
- Claude -> Gemini: VERDICT_R<N>.md (written to .tmp.<pid>, fsynced, os.replace)
  Line 1:
    <!-- CLAUDE-REVIEW-COMPLETE <slice>-r<N> commit=GO|NO_GO release=GO|NO_GO head=<sha> [decision_required=true] -->
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_BUS_DIR = "data/private/review_bus"
IGNORED_UNTRACKED_PREFIXES = (".licenses/", "data/private/")

HANDOFF_RE = re.compile(
    r"^<!-- GEMINI-HANDOFF-READY (?P<tag>[A-Za-z0-9_.\-]+)-r(?P<round>\d+) "
    r"head=(?P<head>[0-9a-f]{40}) diff_sha1=(?P<diff_sha1>[0-9a-f]{40}) "
    r"base=(?P<base>\S+) worktree=(?P<worktree>.+?) -->$"
)

VERDICT_RE = re.compile(
    r"^<!-- CLAUDE-REVIEW-COMPLETE (?P<tag>[A-Za-z0-9_.\-]+)-r(?P<round>\d+) "
    r"commit=(?P<commit>GO|NO_GO) release=(?P<release>GO|NO_GO) "
    r"head=(?P<head>[0-9a-f]{7,40})"
    r"(?P<extra>(?: [a-z_]+=[A-Za-z0-9_.\-]+)*) -->$"
)

SLICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
HANDOFF_FILE_RE = re.compile(r"^HANDOFF_R(\d+)\.md$")
VERDICT_FILE_RE = re.compile(r"^VERDICT_R(\d+)\.md$")


def validate_slice(name: str) -> str:
    if not SLICE_NAME_RE.match(name):
        raise ValueError(
            f"invalid slice name {name!r}: use 1-64 chars from [A-Za-z0-9_.-] starting with alnum"
        )
    return name


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = content.encode("utf-8")
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            raise
        os.replace(str(tmp_path), str(path))
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def run_git(worktree: Path, args: List[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(worktree), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def dirty_entries(worktree: Path) -> List[str]:
    res = run_git(worktree, ["status", "--porcelain=v1", "-uall"])
    dirty: List[str] = []
    for raw in res.stdout.decode("utf-8", errors="replace").splitlines():
        if len(raw) < 4:
            continue
        code = raw[:2]
        rel = raw[3:]
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if code == "??" and any(rel.startswith(pfx) for pfx in IGNORED_UNTRACKED_PREFIXES):
            continue
        dirty.append(raw)
    return dirty


def compute_git_identity(worktree: Path, base: str) -> Tuple[str, str, str, List[str]]:
    head = run_git(worktree, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()
    diff_bytes = run_git(worktree, ["diff", "--no-color", f"{base}..HEAD"]).stdout
    diff_sha1 = hashlib.sha1(diff_bytes).hexdigest()
    name_status = (
        run_git(worktree, ["diff", "--name-status", f"{base}..HEAD"])
        .stdout.decode("utf-8", errors="replace")
        .strip()
    )
    dirty = dirty_entries(worktree)
    return head, diff_sha1, name_status, dirty


def parse_handoff_sentinel(path: Path) -> Optional[Dict[str, object]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline().rstrip("\r\n")
    except OSError:
        return None
    m = HANDOFF_RE.match(first_line)
    if not m:
        return None
    return {
        "slice": m.group("tag"),
        "round": int(m.group("round")),
        "head": m.group("head"),
        "diff_sha1": m.group("diff_sha1"),
        "base": m.group("base"),
        "worktree": m.group("worktree"),
        "path": str(path),
        "sentinel": first_line,
    }


def parse_verdict_sentinel(path: Path) -> Optional[Dict[str, object]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline().rstrip("\r\n")
    except OSError:
        return None
    m = VERDICT_RE.match(first_line)
    if not m:
        return None
    extras: Dict[str, str] = {}
    for tok in (m.group("extra") or "").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            extras[k] = v
    return {
        "slice": m.group("tag"),
        "round": int(m.group("round")),
        "commit": m.group("commit"),
        "release": m.group("release"),
        "head": m.group("head"),
        "decision_required": extras.get("decision_required", "false").lower() == "true",
        "extras": extras,
        "path": str(path),
        "sentinel": first_line,
    }


def verify_handoff_worktree(info: Dict[str, object]) -> Tuple[bool, str, str]:
    wt = Path(str(info["worktree"]))
    base = str(info["base"])
    expected_head = str(info["head"])
    expected_diff = str(info["diff_sha1"])
    if not wt.exists():
        return False, f"TREE_DRIFT: worktree does not exist: {wt}", ""
    try:
        live_head, live_diff, name_status, dirty = compute_git_identity(wt, base)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        return False, f"TREE_DRIFT: git error inspecting {wt}: {stderr}", ""
    if dirty:
        sample = ", ".join(dirty[:5])
        return False, f"TREE_DRIFT: worktree is dirty ({len(dirty)} entry/ies): {sample}", ""
    if live_head != expected_head:
        return (
            False,
            f"TREE_DRIFT: HEAD mismatch (expected {expected_head}, live {live_head})",
            "",
        )
    if live_diff != expected_diff:
        return (
            False,
            f"TREE_DRIFT: diff_sha1 mismatch vs {base} (expected {expected_diff}, live {live_diff})",
            "",
        )
    return True, "OK", name_status


def cmd_emit_handoff(args: argparse.Namespace) -> int:
    slice_name = validate_slice(args.slice)
    if args.round < 1:
        print("error: --round must be >= 1", file=sys.stderr)
        return 2
    wt = Path(args.worktree).expanduser().resolve()
    if not wt.exists():
        print(f"error: worktree not found: {wt}", file=sys.stderr)
        return 2
    bus_dir = Path(args.bus_dir).expanduser().resolve()
    head, diff_sha1, name_status, dirty = compute_git_identity(wt, args.base)
    if dirty and not args.allow_dirty:
        print(
            f"error: refusing to emit handoff for dirty worktree {wt} ({len(dirty)} entry/ies):\n"
            + "\n".join(dirty[:20]),
            file=sys.stderr,
        )
        return 3

    summary = ""
    if args.summary_file:
        summary = Path(args.summary_file).read_text(encoding="utf-8").strip()
    elif args.summary:
        summary = args.summary.strip()

    gates_text = ""
    if args.gates_file:
        gates_text = Path(args.gates_file).read_text(encoding="utf-8").strip()

    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sentinel = (
        f"<!-- GEMINI-HANDOFF-READY {slice_name}-r{args.round} "
        f"head={head} diff_sha1={diff_sha1} base={args.base} worktree={wt} -->"
    )
    changed_lines = name_status.splitlines() if name_status else []
    changed_block = name_status if name_status else "(no committed diff vs base)"

    lines = [
        sentinel,
        f"# FERRIC Review Handoff: `{slice_name}` Round {args.round}",
        "",
        f"- **Generated (UTC):** `{utc_now}`",
        f"- **Slice / Round:** `{slice_name}` / `R{args.round}`",
        f"- **Worktree:** `{wt}`",
        f"- **Base / HEAD:** `{args.base}`..`{head}`",
        f"- **Diff SHA-1 (`git diff --no-color {args.base}..HEAD`):** `{diff_sha1}`",
        f"- **Changed files:** `{len(changed_lines)}`",
        "",
        "## Adversarial Review Charter",
        "",
        "Treat any smoke command, test list, or summary below strictly as an **optional starting point**.",
        "Do **not** limit your review to what Gemini wrote or tested. Probe adversarially beyond this bundle:",
        "state interleavings, edge cases, security/memory limits, clean-room provenance, field-strength/physics",
        "invariants, `wasm32` / cross-platform portability, and real interactive UI/browser behavior.",
        "",
        "When complete, atomically write your verdict (`.tmp` -> `fsync` -> `mv`) to:",
        f"`{bus_dir / slice_name / f'VERDICT_R{args.round}.md'}`",
        "with Line 1:",
        f"`<!-- CLAUDE-REVIEW-COMPLETE {slice_name}-r{args.round} commit=GO|NO_GO release=GO|NO_GO head={head[:7]} -->`",
        "",
        "## Summary of Changes",
        "",
        summary if summary else "_(No summary provided.)_",
        "",
        f"## Changed Files (`{args.base}..HEAD`)",
        "",
        "```text",
        changed_block,
        "```",
    ]
    if args.smoke_cmd:
        lines.extend(
            [
                "",
                "## Optional Baseline Smoke Command (Starting Point Only)",
                "",
                "```sh",
                args.smoke_cmd.strip(),
                "```",
            ]
        )
    if gates_text:
        lines.extend(
            [
                "",
                "## Local Gate Evidence",
                "",
                gates_text,
            ]
        )
    out_path = bus_dir / slice_name / f"HANDOFF_R{args.round}.md"
    atomic_write_text(out_path, "\n".join(lines) + "\n")
    if args.json:
        print(
            json.dumps(
                {
                    "slice": slice_name,
                    "round": args.round,
                    "head": head,
                    "diff_sha1": diff_sha1,
                    "base": args.base,
                    "worktree": str(wt),
                    "changed_files": len(changed_lines),
                    "handoff_path": str(out_path),
                }
            )
        )
    else:
        print(f"[review_bus] Emitted {out_path} (head={head[:12]}, diff_sha1={diff_sha1[:12]})")
    return 0


def find_pending_handoffs(
    bus_dir: Path, slice_filter: Optional[str], round_filter: Optional[int]
) -> List[Dict[str, object]]:
    if not bus_dir.exists():
        return []
    slices: List[Path]
    if slice_filter:
        p = bus_dir / validate_slice(slice_filter)
        slices = [p] if p.is_dir() else []
    else:
        slices = sorted(d for d in bus_dir.iterdir() if d.is_dir())
    found: List[Dict[str, object]] = []
    for sdir in slices:
        for entry in sorted(sdir.iterdir()):
            m = HANDOFF_FILE_RE.match(entry.name)
            if not m:
                continue
            rnum = int(m.group(1))
            if round_filter is not None and rnum != round_filter:
                continue
            verdict_path = sdir / f"VERDICT_R{rnum}.md"
            if round_filter is None and verdict_path.is_file():
                continue
            info = parse_handoff_sentinel(entry)
            if not info:
                continue
            if info["slice"] != sdir.name or info["round"] != rnum:
                continue
            found.append(info)
    found.sort(key=lambda x: (str(x["slice"]), int(x["round"])))
    return found


def cmd_wait_handoff(args: argparse.Namespace) -> int:
    bus_dir = Path(args.bus_dir).expanduser().resolve()
    start = time.monotonic()
    while True:
        pending = find_pending_handoffs(bus_dir, args.slice, args.round)
        if pending:
            info = pending[0]
            ok, msg, name_status = verify_handoff_worktree(info)
            changed_files = len(name_status.splitlines()) if name_status else 0
            if not ok:
                if args.json:
                    print(json.dumps({"ok": False, "error": msg, **info}))
                else:
                    print(f"[review_bus] {msg}", file=sys.stderr)
                    print(f"slice={info['slice']} round=R{info['round']} handoff={info['path']}", file=sys.stderr)
                return 4
            if args.json:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            **info,
                            "changed_files": changed_files,
                            "changed_list": name_status.splitlines() if name_status else [],
                        }
                    )
                )
            else:
                print(f"HANDOFF READY: {info['slice']} R{info['round']}")
                print(f"head: {info['head']}  diff_sha1: {str(info['diff_sha1'])[:12]}  base: {info['base']}")
                print(f"worktree: {info['worktree']}")
                print(f"changed_files: {changed_files} (verified clean, HEAD & diff_sha1 match)")
                print(f"handoff: {info['path']}")
            return 0
        if args.timeout > 0 and (time.monotonic() - start) >= args.timeout:
            print("[review_bus] timed out waiting for handoff", file=sys.stderr)
            return 124
        time.sleep(max(0.05, args.poll))


def cmd_emit_verdict(args: argparse.Namespace) -> int:
    slice_name = validate_slice(args.slice)
    if args.round < 1:
        print("error: --round must be >= 1", file=sys.stderr)
        return 2
    head = args.head.strip().lower()
    if not re.match(r"^[0-9a-f]{7,40}$", head):
        print(f"error: invalid --head SHA {args.head!r}", file=sys.stderr)
        return 2
    bus_dir = Path(args.bus_dir).expanduser().resolve()
    extra = " decision_required=true" if args.decision_required else ""
    sentinel = (
        f"<!-- CLAUDE-REVIEW-COMPLETE {slice_name}-r{args.round} "
        f"commit={args.commit} release={args.release} head={head}{extra} -->"
    )
    body = ""
    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8").strip()
    elif args.body:
        body = args.body.strip()
    content = sentinel + "\n" + (body + "\n" if body else "")
    out_path = bus_dir / slice_name / f"VERDICT_R{args.round}.md"
    atomic_write_text(out_path, content)
    if args.json:
        print(
            json.dumps(
                {
                    "slice": slice_name,
                    "round": args.round,
                    "commit": args.commit,
                    "release": args.release,
                    "head": head,
                    "decision_required": bool(args.decision_required),
                    "verdict_path": str(out_path),
                }
            )
        )
    else:
        print(
            f"[review_bus] Emitted {out_path} "
            f"(commit={args.commit}, release={args.release}, head={head[:12]})"
        )
    return 0


def cmd_wait_verdict(args: argparse.Namespace) -> int:
    slice_name = validate_slice(args.slice)
    if args.round < 1:
        print("error: --round must be >= 1", file=sys.stderr)
        return 2
    bus_dir = Path(args.bus_dir).expanduser().resolve()
    target = bus_dir / slice_name / f"VERDICT_R{args.round}.md"
    expected_head = args.head.strip().lower() if args.head else None
    start = time.monotonic()
    while True:
        if target.is_file():
            info = parse_verdict_sentinel(target)
            if info:
                if info["slice"] != slice_name or info["round"] != args.round:
                    print(
                        f"[review_bus] VERDICT_MISMATCH: expected {slice_name}-r{args.round}, "
                        f"got {info['slice']}-r{info['round']}",
                        file=sys.stderr,
                    )
                    return 5
                if expected_head:
                    live_h = str(info["head"])
                    if not (expected_head.startswith(live_h) or live_h.startswith(expected_head)):
                        print(
                            f"[review_bus] HEAD_MISMATCH: expected {expected_head}, verdict head={live_h}",
                            file=sys.stderr,
                        )
                        return 6
                if args.json:
                    print(json.dumps({"ok": True, **info}))
                else:
                    dec = " decision_required=true" if info["decision_required"] else ""
                    print(
                        f"VERDICT READY: {slice_name} R{args.round} "
                        f"commit={info['commit']} release={info['release']} head={info['head']}{dec}"
                    )
                    print(f"verdict: {info['path']}")
                return 0
        if args.timeout > 0 and (time.monotonic() - start) >= args.timeout:
            print(f"[review_bus] timed out waiting for {target}", file=sys.stderr)
            return 124
        time.sleep(max(0.05, args.poll))


def cmd_status(args: argparse.Namespace) -> int:
    bus_dir = Path(args.bus_dir).expanduser().resolve()
    rows: List[Dict[str, object]] = []
    if bus_dir.is_dir():
        for sdir in sorted(d for d in bus_dir.iterdir() if d.is_dir()):
            handoffs: Dict[int, Dict[str, object]] = {}
            verdicts: Dict[int, Dict[str, object]] = {}
            for entry in sorted(sdir.iterdir()):
                mh = HANDOFF_FILE_RE.match(entry.name)
                if mh:
                    info = parse_handoff_sentinel(entry)
                    if info:
                        handoffs[int(mh.group(1))] = info
                    continue
                mv = VERDICT_FILE_RE.match(entry.name)
                if mv:
                    info = parse_verdict_sentinel(entry)
                    if info:
                        verdicts[int(mv.group(1))] = info
            if not handoffs and not verdicts:
                continue
            latest_h = max(handoffs) if handoffs else None
            latest_v = max(verdicts) if verdicts else None
            pending_rounds = sorted(r for r in handoffs if r not in verdicts)
            vinfo = verdicts[latest_v] if latest_v is not None else None
            rows.append(
                {
                    "slice": sdir.name,
                    "latest_handoff": f"R{latest_h}" if latest_h is not None else "-",
                    "latest_verdict": f"R{latest_v}" if latest_v is not None else "-",
                    "commit": str(vinfo["commit"]) if vinfo else "-",
                    "release": str(vinfo["release"]) if vinfo else "-",
                    "decision_required": bool(vinfo["decision_required"]) if vinfo else False,
                    "pending_rounds": [f"R{r}" for r in pending_rounds],
                }
            )
    if args.json:
        print(json.dumps({"bus_dir": str(bus_dir), "slices": rows}, indent=2))
        return 0
    if not rows:
        print(f"No slices in {bus_dir}")
        return 0
    print(f"{'SLICE':<24} {'HANDOFF':<8} {'VERDICT':<8} {'COMMIT':<7} {'RELEASE':<8} PENDING")
    for r in rows:
        pend = ",".join(r["pending_rounds"]) if r["pending_rounds"] else "-"
        print(
            f"{str(r['slice']):<24} {str(r['latest_handoff']):<8} {str(r['latest_verdict']):<8} "
            f"{str(r['commit']):<7} {str(r['release']):<8} {pend}"
        )
    return 0


def run_self_test() -> int:
    def init_repo(root: Path) -> Tuple[str, str]:
        subprocess.run(["git", "init", "-b", "main", str(root)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
        (root / "a.txt").write_text("base\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "base"], check=True, stdout=subprocess.DEVNULL)
        base_sha = run_git(root, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()
        (root / "a.txt").write_text("base\nchange\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "change"], check=True, stdout=subprocess.DEVNULL)
        head_sha = run_git(root, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()
        return base_sha, head_sha

    script = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bus = tmp / "bus"
        wt1 = tmp / "wt1"
        wt2 = tmp / "wt2"
        base1, head1 = init_repo(wt1)
        base2, head2 = init_repo(wt2)
        # Ignored untracked files must not trip clean check.
        (wt1 / ".licenses").mkdir()
        (wt1 / ".licenses" / "foo.txt").write_text("ok\n", encoding="utf-8")

        # 1. emit-handoff + wait-handoff across two slices
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-handoff",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_1_mol",
                "--round",
                "1",
                "--worktree",
                str(wt1),
                "--base",
                base1,
                "--summary",
                "test slice 1",
                "--smoke-cmd",
                "cargo test -p nmr-core",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-handoff",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_2_render",
                "--round",
                "1",
                "--worktree",
                str(wt2),
                "--base",
                base2,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wh = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-handoff",
                "--bus-dir",
                str(bus),
                "--timeout",
                "2",
                "--json",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        wh_data = json.loads(wh.stdout)
        assert wh_data["slice"] == "t32_1_mol" and wh_data["head"] == head1, wh_data
        assert wh_data["changed_files"] == 1, wh_data

        # 2. emit-verdict + wait-verdict + status
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-verdict",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_1_mol",
                "--round",
                "1",
                "--commit",
                "GO",
                "--release",
                "NO_GO",
                "--head",
                head1[:7],
                "--body",
                "Looks solid; adversarial probes passed.",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wv = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-verdict",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_1_mol",
                "--round",
                "1",
                "--head",
                head1,
                "--timeout",
                "2",
                "--json",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        wv_data = json.loads(wv.stdout)
        assert wv_data["commit"] == "GO" and wv_data["release"] == "NO_GO", wv_data

        # 3. HEAD mismatch rejected
        bad_head = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-verdict",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_1_mol",
                "--round",
                "1",
                "--head",
                "0" * 40,
                "--timeout",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert bad_head.returncode == 6, bad_head

        # 4. Multi-slice discovery picks up t32_2_render after t32_1_mol is answered
        wh2 = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-handoff",
                "--bus-dir",
                str(bus),
                "--timeout",
                "2",
                "--json",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert json.loads(wh2.stdout)["slice"] == "t32_2_render"

        # 5. TREE_DRIFT detection on dirty worktree
        (wt2 / "a.txt").write_text("dirty\n", encoding="utf-8")
        drift = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-handoff",
                "--bus-dir",
                str(bus),
                "--slice",
                "t32_2_render",
                "--timeout",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert drift.returncode == 4 and "TREE_DRIFT" in drift.stderr, drift

        # 6. status shows both slices accurately
        st = subprocess.run(
            [sys.executable, str(script), "status", "--bus-dir", str(bus), "--json"],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        st_data = json.loads(st.stdout)
        by_slice = {r["slice"]: r for r in st_data["slices"]}
        assert by_slice["t32_1_mol"]["pending_rounds"] == []
        assert by_slice["t32_2_render"]["pending_rounds"] == ["R1"]
        assert head2 in (bus / "t32_2_render" / "HANDOFF_R1.md").read_text(encoding="utf-8")

        # 7. Ensure no temp files leaked
        leftover_tmp = list(bus.rglob("*.tmp.*"))
        assert not leftover_tmp, f"leaked tmp files: {leftover_tmp}"

    print("review_bus.py self-tests passed (7/7 checks)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Atomic file-bus handoff & watcher for FERRIC reviews.")
    p.add_argument("--self-test", action="store_true", help="Run built-in end-to-end tests.")
    sub = p.add_subparsers(dest="cmd")

    eh = sub.add_parser("emit-handoff", help="Atomically emit HANDOFF_R<N>.md for a frozen worktree.")
    eh.add_argument("--slice", required=True)
    eh.add_argument("--round", required=True, type=int)
    eh.add_argument("--worktree", required=True)
    eh.add_argument("--base", default="main")
    eh.add_argument("--summary", default="")
    eh.add_argument("--summary-file", default="")
    eh.add_argument("--smoke-cmd", default="")
    eh.add_argument("--gates-file", default="")
    eh.add_argument("--bus-dir", default=DEFAULT_BUS_DIR)
    eh.add_argument("--allow-dirty", action="store_true")
    eh.add_argument("--json", action="store_true")

    wh = sub.add_parser("wait-handoff", help="Wait for an unreviewed HANDOFF_R<N>.md and verify tree integrity.")
    wh.add_argument("--bus-dir", default=DEFAULT_BUS_DIR)
    wh.add_argument("--slice", default=None)
    wh.add_argument("--round", default=None, type=int)
    wh.add_argument("--poll", default=2.0, type=float)
    wh.add_argument("--timeout", default=0.0, type=float)
    wh.add_argument("--json", action="store_true")

    ev = sub.add_parser("emit-verdict", help="Atomically emit VERDICT_R<N>.md with CLAUDE-REVIEW-COMPLETE sentinel.")
    ev.add_argument("--slice", required=True)
    ev.add_argument("--round", required=True, type=int)
    ev.add_argument("--commit", required=True, choices=("GO", "NO_GO"))
    ev.add_argument("--release", required=True, choices=("GO", "NO_GO"))
    ev.add_argument("--head", required=True)
    ev.add_argument("--body", default="")
    ev.add_argument("--body-file", default="")
    ev.add_argument("--decision-required", action="store_true")
    ev.add_argument("--bus-dir", default=DEFAULT_BUS_DIR)
    ev.add_argument("--json", action="store_true")

    wv = sub.add_parser("wait-verdict", help="Wait for VERDICT_R<N>.md matching slice, round, and optional HEAD.")
    wv.add_argument("--slice", required=True)
    wv.add_argument("--round", required=True, type=int)
    wv.add_argument("--head", default=None)
    wv.add_argument("--poll", default=2.0, type=float)
    wv.add_argument("--timeout", default=0.0, type=float)
    wv.add_argument("--bus-dir", default=DEFAULT_BUS_DIR)
    wv.add_argument("--json", action="store_true")

    st = sub.add_parser("status", help="List all slices, latest handoffs/verdicts, and pending reviews.")
    st.add_argument("--bus-dir", default=DEFAULT_BUS_DIR)
    st.add_argument("--json", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "emit-handoff":
        return cmd_emit_handoff(args)
    if args.cmd == "wait-handoff":
        return cmd_wait_handoff(args)
    if args.cmd == "emit-verdict":
        return cmd_emit_verdict(args)
    if args.cmd == "wait-verdict":
        return cmd_wait_verdict(args)
    if args.cmd == "status":
        return cmd_status(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
