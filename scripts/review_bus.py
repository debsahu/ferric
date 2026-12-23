#!/usr/bin/env python3
"""Atomic file-bus handoff and watcher helper for FERRIC Gemini <-> Claude reviews.

Provenance: Original clean-room developer workflow utility (MIT License).
Zero third-party dependencies (Python 3.9+ stdlib only).

Protocol (default directory resolved via `git rev-parse --git-common-dir` to the
main checkout's `data/private/review_bus/<slice>/`, git-ignored):
- Gemini -> Claude: HANDOFF_R<N>.md (written to .tmp.<pid>, fsynced, os.replace)
  Line 1:
    <!-- GEMINI-HANDOFF-READY <slice>-r<N> head=<sha40> diff_sha1=<sha40> base=<base_sha40> worktree=<abs_path> -->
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

DEFAULT_BUS_REL = Path("data") / "private" / "review_bus"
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


def resolve_default_bus_dir(cwd: Optional[Path] = None) -> Path:
    """Resolve the shared review bus directory anchored in the main git checkout."""
    anchor = (cwd or Path.cwd()).resolve()
    try:
        res = subprocess.run(
            ["git", "-C", str(anchor), "rev-parse", "--git-common-dir"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        raw = res.stdout.decode("utf-8").strip()
        if raw:
            common_dir = Path(raw)
            if not common_dir.is_absolute():
                common_dir = (anchor / common_dir).resolve()
            else:
                common_dir = common_dir.resolve()
            # Main checkout root is parent of `.git`.
            main_root = common_dir.parent
            return (main_root / DEFAULT_BUS_REL).resolve()
    except (subprocess.CalledProcessError, OSError):
        pass
    return (anchor / DEFAULT_BUS_REL).resolve()


def resolve_bus_dir(explicit: Optional[str], cwd: Optional[Path] = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    return resolve_default_bus_dir(cwd=cwd)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = content.encode("utf-8")
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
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


def resolve_base_sha(worktree: Path, base_ref: str) -> str:
    """Resolve `base_ref` to an immutable merge-base commit SHA against HEAD."""
    mb = run_git(worktree, ["merge-base", base_ref, "HEAD"], check=False)
    if mb.returncode == 0:
        sha = mb.stdout.decode("utf-8").strip()
        if re.match(r"^[0-9a-f]{40}$", sha):
            return sha
    return run_git(worktree, ["rev-parse", f"{base_ref}^{{commit}}"]).stdout.decode("utf-8").strip()


def compute_git_identity(worktree: Path, base_sha: str) -> Tuple[str, str, str, List[str]]:
    head = run_git(worktree, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()
    diff_bytes = run_git(worktree, ["diff", "--no-color", f"{base_sha}..HEAD"]).stdout
    diff_sha1 = hashlib.sha1(diff_bytes).hexdigest()
    name_status = (
        run_git(worktree, ["diff", "--name-status", f"{base_sha}..HEAD"])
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
    base_sha = str(info["base"])
    expected_head = str(info["head"])
    expected_diff = str(info["diff_sha1"])
    if not wt.exists():
        return False, f"TREE_DRIFT: worktree does not exist: {wt}", ""
    try:
        live_head, live_diff, name_status, dirty = compute_git_identity(wt, base_sha)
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
            f"TREE_DRIFT: diff_sha1 mismatch vs {base_sha} (expected {expected_diff}, live {live_diff})",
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
    bus_dir = resolve_bus_dir(args.bus_dir, cwd=wt)
    base_sha = resolve_base_sha(wt, args.base)
    head, diff_sha1, name_status, dirty = compute_git_identity(wt, base_sha)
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

    files_read: List[str] = []
    if args.files_read_file:
        files_read.extend(
            line.strip()
            for line in Path(args.files_read_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.files_read:
        files_read.extend(item.strip() for item in args.files_read.split(",") if item.strip())

    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sentinel = (
        f"<!-- GEMINI-HANDOFF-READY {slice_name}-r{args.round} "
        f"head={head} diff_sha1={diff_sha1} base={base_sha} worktree={wt} -->"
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
        f"- **Base ref / Merge-base SHA:** `{args.base}` -> `{base_sha}`",
        f"- **HEAD:** `{head}`",
        f"- **Diff SHA-1 (`git diff --no-color {base_sha}..HEAD`):** `{diff_sha1}`",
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
        f"## Changed Files (`{base_sha[:12]}..{head[:12]}`)",
        "",
        "```text",
        changed_block,
        "```",
    ]
    if files_read:
        lines.extend(
            [
                "",
                "## Clean-Room Audit: Files Read by Implementer",
                "",
                "```text",
                "\n".join(files_read),
                "```",
            ]
        )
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
                    "base": base_sha,
                    "base_ref": args.base,
                    "worktree": str(wt),
                    "changed_files": len(changed_lines),
                    "files_read_count": len(files_read),
                    "handoff_path": str(out_path),
                }
            )
        )
    else:
        print(
            f"[review_bus] Emitted {out_path} "
            f"(base={base_sha[:12]}, head={head[:12]}, diff_sha1={diff_sha1[:12]})"
        )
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
    bus_dir = resolve_bus_dir(args.bus_dir)
    start = time.monotonic()
    while True:
        pending = find_pending_handoffs(bus_dir, args.slice, args.round)
        if pending:
            ready: List[Dict[str, object]] = []
            drifted: List[Dict[str, object]] = []
            for info in pending:
                ok, msg, name_status = verify_handoff_worktree(info)
                changed_files = len(name_status.splitlines()) if name_status else 0
                if ok:
                    ready.append(
                        {
                            "ok": True,
                            **info,
                            "changed_files": changed_files,
                            "changed_list": name_status.splitlines() if name_status else [],
                        }
                    )
                else:
                    drifted.append({"ok": False, "error": msg, **info})

            if args.json:
                print(
                    json.dumps(
                        {
                            "ok": len(ready) > 0,
                            "bus_dir": str(bus_dir),
                            "ready_count": len(ready),
                            "drifted_count": len(drifted),
                            "ready": ready,
                            "drifted": drifted,
                        }
                    )
                )
            else:
                for idx, item in enumerate(ready):
                    if idx > 0:
                        print("")
                    print(f"HANDOFF READY: {item['slice']} R{item['round']}")
                    print(
                        f"head: {item['head']}  diff_sha1: {str(item['diff_sha1'])[:12]}  "
                        f"base: {str(item['base'])[:12]}"
                    )
                    print(f"worktree: {item['worktree']}")
                    print(
                        f"changed_files: {item['changed_files']} "
                        "(verified clean, HEAD & diff_sha1 match)"
                    )
                    print(f"handoff: {item['path']}")
                for item in drifted:
                    print(
                        f"[review_bus] DRIFTED (not blocking healthy slices): "
                        f"{item['slice']} R{item['round']} — {item['error']}",
                        file=sys.stderr,
                    )
                    print(f"  handoff: {item['path']}", file=sys.stderr)
            return 0 if ready else 4
        if args.timeout > 0 and (time.monotonic() - start) >= args.timeout:
            print(f"[review_bus] timed out waiting for handoff in {bus_dir}", file=sys.stderr)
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
    bus_dir = resolve_bus_dir(args.bus_dir)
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
    bus_dir = resolve_bus_dir(args.bus_dir)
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
    bus_dir = resolve_bus_dir(args.bus_dir)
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
    script = Path(__file__).resolve()

    def init_main_repo(root: Path) -> str:
        subprocess.run(["git", "init", "-b", "main", str(root)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
        (root / "base.txt").write_text("base\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "base.txt"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "base"], check=True, stdout=subprocess.DEVNULL)
        return run_git(root, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_repo = tmp / "repo"
        wt1 = tmp / "wt1"
        wt2 = tmp / "wt2"
        base_sha = init_main_repo(main_repo)

        # Create two real linked git worktrees branching from main.
        subprocess.run(["git", "-C", str(main_repo), "worktree", "add", "-b", "slice1", str(wt1), "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(main_repo), "worktree", "add", "-b", "slice2", str(wt2), "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        (wt1 / "s1.txt").write_text("s1\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(wt1), "add", "s1.txt"], check=True)
        subprocess.run(["git", "-C", str(wt1), "commit", "-m", "s1"], check=True, stdout=subprocess.DEVNULL)
        head1 = run_git(wt1, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()
        (wt1 / ".licenses").mkdir()
        (wt1 / ".licenses" / "foo.txt").write_text("ok\n", encoding="utf-8")

        (wt2 / "s2.txt").write_text("s2\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(wt2), "add", "s2.txt"], check=True)
        subprocess.run(["git", "-C", str(wt2), "commit", "-m", "s2"], check=True, stdout=subprocess.DEVNULL)
        head2 = run_git(wt2, ["rev-parse", "HEAD"]).stdout.decode("utf-8").strip()

        # 1. Default --bus-dir from linked worktrees resolves to main_repo/data/private/review_bus!
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-handoff",
                "--slice",
                "t32_1_mol",
                "--round",
                "1",
                "--worktree",
                str(wt1),
                "--base",
                "main",
                "--summary",
                "test slice 1",
                "--files-read",
                "docs/specs/26-clean-room-2d-chem-engine.md,crates/nmr-core/src/lib.rs",
                "--smoke-cmd",
                "cargo test -p nmr-core",
            ],
            cwd=str(wt1),
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-handoff",
                "--slice",
                "t32_2_render",
                "--round",
                "1",
                "--worktree",
                str(wt2),
                "--base",
                "main",
            ],
            cwd=str(wt2),
            check=True,
            stdout=subprocess.DEVNULL,
        )
        expected_bus = main_repo / "data" / "private" / "review_bus"
        h1_path = expected_bus / "t32_1_mol" / "HANDOFF_R1.md"
        assert h1_path.is_file(), f"handoff missing from main repo bus: {h1_path}"
        assert not (wt1 / "data" / "private" / "review_bus").exists(), "must not write into worktree data/private"
        h1_text = h1_path.read_text(encoding="utf-8")
        assert f"base={base_sha}" in h1_text.splitlines()[0], f"sentinel must store immutable merge-base SHA: {h1_text.splitlines()[0]}"
        assert "## Clean-Room Audit: Files Read by Implementer" in h1_text
        assert "docs/specs/26-clean-room-2d-chem-engine.md" in h1_text

        # 2. Advance main AFTER emitting handoffs — must NOT cause false TREE_DRIFT!
        (main_repo / "main_advance.txt").write_text("moved\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(main_repo), "add", "main_advance.txt"], check=True)
        subprocess.run(["git", "-C", str(main_repo), "commit", "-m", "advance main"], check=True, stdout=subprocess.DEVNULL)

        wh = subprocess.run(
            [sys.executable, str(script), "wait-handoff", "--timeout", "2", "--json"],
            cwd=str(main_repo),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        wh_data = json.loads(wh.stdout)
        assert wh_data["ok"] is True and wh_data["ready_count"] == 2 and wh_data["drifted_count"] == 0, wh_data
        ready_slices = [r["slice"] for r in wh_data["ready"]]
        assert ready_slices == ["t32_1_mol", "t32_2_render"], ready_slices
        assert wh_data["ready"][0]["head"] == head1 and wh_data["ready"][1]["head"] == head2

        # 3. Drift slice 1 only — slice 2 must STILL be returned in ready without being blocked!
        (wt1 / "s1.txt").write_text("dirty\n", encoding="utf-8")
        wh_mixed = subprocess.run(
            [sys.executable, str(script), "wait-handoff", "--timeout", "2", "--json"],
            cwd=str(main_repo),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        mixed = json.loads(wh_mixed.stdout)
        assert mixed["ok"] is True and mixed["ready_count"] == 1 and mixed["drifted_count"] == 1, mixed
        assert mixed["ready"][0]["slice"] == "t32_2_render"
        assert mixed["drifted"][0]["slice"] == "t32_1_mol"
        assert "TREE_DRIFT" in mixed["drifted"][0]["error"]

        # 4. If ONLY drifted slice is queried, exit code must be 4.
        only_drift = subprocess.run(
            [sys.executable, str(script), "wait-handoff", "--slice", "t32_1_mol", "--timeout", "1"],
            cwd=str(main_repo),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert only_drift.returncode == 4 and "TREE_DRIFT" in only_drift.stderr, only_drift

        # 5. emit-verdict + wait-verdict (default bus dir) + HEAD mismatch rejection
        subprocess.run(
            [
                sys.executable,
                str(script),
                "emit-verdict",
                "--slice",
                "t32_2_render",
                "--round",
                "1",
                "--commit",
                "GO",
                "--release",
                "NO_GO",
                "--head",
                head2[:7],
                "--body",
                "Solid.",
            ],
            cwd=str(main_repo),
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wv = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-verdict",
                "--slice",
                "t32_2_render",
                "--round",
                "1",
                "--head",
                head2,
                "--timeout",
                "2",
                "--json",
            ],
            cwd=str(wt2),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        wv_data = json.loads(wv.stdout)
        assert wv_data["commit"] == "GO" and wv_data["release"] == "NO_GO", wv_data

        bad_head = subprocess.run(
            [
                sys.executable,
                str(script),
                "wait-verdict",
                "--slice",
                "t32_2_render",
                "--round",
                "1",
                "--head",
                "0" * 40,
                "--timeout",
                "1",
            ],
            cwd=str(main_repo),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert bad_head.returncode == 6, bad_head

        # 6. status + zero leaked temp files
        st = subprocess.run(
            [sys.executable, str(script), "status", "--json"],
            cwd=str(main_repo),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        by_slice = {r["slice"]: r for r in json.loads(st.stdout)["slices"]}
        assert by_slice["t32_1_mol"]["pending_rounds"] == ["R1"]
        assert by_slice["t32_2_render"]["pending_rounds"] == []
        assert not list(expected_bus.rglob("*.tmp.*"))

    print("review_bus.py self-tests passed (6/6 worktree/merge-base/multi-slice checks)")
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
    eh.add_argument("--files-read", default="")
    eh.add_argument("--files-read-file", default="")
    eh.add_argument("--smoke-cmd", default="")
    eh.add_argument("--gates-file", default="")
    eh.add_argument("--bus-dir", default=None)
    eh.add_argument("--allow-dirty", action="store_true")
    eh.add_argument("--json", action="store_true")

    wh = sub.add_parser(
        "wait-handoff",
        help="Wait for unreviewed HANDOFF_R<N>.md files and verify tree integrity across all pending slices.",
    )
    wh.add_argument("--bus-dir", default=None)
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
    ev.add_argument("--bus-dir", default=None)
    ev.add_argument("--json", action="store_true")

    wv = sub.add_parser("wait-verdict", help="Wait for VERDICT_R<N>.md matching slice, round, and optional HEAD.")
    wv.add_argument("--slice", required=True)
    wv.add_argument("--round", required=True, type=int)
    wv.add_argument("--head", default=None)
    wv.add_argument("--poll", default=2.0, type=float)
    wv.add_argument("--timeout", default=0.0, type=float)
    wv.add_argument("--bus-dir", default=None)
    wv.add_argument("--json", action="store_true")

    st = sub.add_parser("status", help="List all slices, latest handoffs/verdicts, and pending reviews.")
    st.add_argument("--bus-dir", default=None)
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
