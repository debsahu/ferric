#!/usr/bin/env bash
# Deterministic builder for the zero-install wasm32 WebGPU browser demo (T16.4 / P17).
#
# Compiles `crates/nmr-gui` for `wasm32-unknown-unknown`, wraps the binary with
# `wasm-bindgen --target web`, validates mobile/tablet WebGPU HTML shell invariants,
# and stages `docs/demo/index.html` into the target output directory ready for local
# static serving or GitHub Pages deployment.
#
# Provenance: Original clean-room build script (MIT License).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
OUT_DIR="$TARGET_DIR/web-demo"
INSTALL_CLI=0
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      if [[ $# -lt 2 ]]; then
        echo "error: missing directory path after --out" >&2
        exit 1
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    --install-cli)
      INSTALL_CLI=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/build_web_demo.sh [--out <dir>] [--install-cli] [--check-only]

Options:
  --out <dir>      Destination folder for index.html + ferric_gui.{js,wasm} (default: ${CARGO_TARGET_DIR:-target}/web-demo)
  --install-cli    Install matching wasm-bindgen-cli version from Cargo.lock if missing/mismatched
  --check-only     Run cargo check for wasm32-unknown-unknown and validate docs/demo/index.html
EOF
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

DEMO_HTML="$REPO_ROOT/docs/demo/index.html"
TRUNK_HTML="$REPO_ROOT/crates/nmr-gui/index.html"

if [[ ! -f "$DEMO_HTML" ]]; then
  echo "error: missing $DEMO_HTML" >&2
  exit 1
fi
if [[ ! -f "$TRUNK_HTML" ]]; then
  echo "error: missing $TRUNK_HTML" >&2
  exit 1
fi

render_demo_shell_html() {
  cat <<'DEMO_EOF'
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <meta name="theme-color" content="#0e131b" />
  <meta name="mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="apple-mobile-web-app-title" content="FERRIC" />
  <link rel="icon" type="image/svg+xml" href="favicon.svg" />
  <link rel="icon" type="image/png" sizes="32x32" href="favicon-32.png" />
  <title>FERRIC — Live WebGPU Browser Workbench Demo</title>
  <style>
    :root {
      --bg: #0e131b;
      --bar-bg: #141c27;
      --bar-border: #253347;
      --text: #dce7f5;
      --muted: #93a8c4;
      --accent: #5fd4ff;
      --ok-bg: rgba(46, 204, 113, 0.16);
      --ok-fg: #6ee7a8;
      --warn-bg: rgba(245, 158, 11, 0.16);
      --warn-fg: #fbbf24;
      --err-bg: rgba(239, 68, 68, 0.16);
      --err-fg: #fca5a5;
    }
    * {
      box-sizing: border-box;
    }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100vh;
      height: 100dvh;
      overflow: hidden;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    body {
      display: flex;
      flex-direction: column;
    }
    html, body, #canvas-wrap, canvas#nmr_canvas {
      touch-action: none;
      -webkit-user-select: none;
      user-select: none;
      -webkit-touch-callout: none;
      overscroll-behavior: none;
    }
    header.demo-bar {
      min-height: calc(28px + env(safe-area-inset-top, 0px));
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding-top: env(safe-area-inset-top, 0px);
      padding-right: calc(10px + env(safe-area-inset-right, 0px));
      padding-bottom: 0;
      padding-left: calc(10px + env(safe-area-inset-left, 0px));
      background: #0f151e;
      border-bottom: 1px solid #1e293b;
      font-size: 11.5px;
      z-index: 20;
      position: relative;
      touch-action: manipulation;
    }
    .demo-brand {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .demo-brand strong {
      color: #f8fafc;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
    }
    .preset-note {
      color: var(--muted);
      font-size: 11px;
      font-weight: 500;
      padding: 1px 7px;
      border-radius: 4px;
      border: 1px solid #253347;
      background: rgba(148, 163, 184, 0.08);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    @media (max-width: 820px) {
      .preset-note {
        display: none;
      }
    }
    .demo-actions {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }
    .cap-badge {
      padding: 1px 7px;
      border-radius: 4px;
      font-size: 10.5px;
      font-weight: 600;
      white-space: nowrap;
      background: rgba(95, 212, 255, 0.12);
      color: var(--accent);
      border: 1px solid rgba(95, 212, 255, 0.25);
    }
    .cap-badge.ok {
      background: var(--ok-bg);
      color: var(--ok-fg);
      border-color: rgba(110, 231, 168, 0.28);
    }
    .cap-badge.warn {
      background: var(--warn-bg);
      color: var(--warn-fg);
      border-color: rgba(251, 191, 36, 0.30);
    }
    .cap-badge.err {
      background: var(--err-bg);
      color: var(--err-fg);
      border-color: rgba(252, 165, 165, 0.30);
    }
    a.manual-link {
      color: #cbd5e1;
      text-decoration: none;
      font-weight: 500;
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 4px;
      border: 1px solid #263449;
      background: rgba(255, 255, 255, 0.03);
      white-space: nowrap;
      touch-action: manipulation;
    }
    a.manual-link:hover {
      color: #ffffff;
      border-color: rgba(95, 212, 255, 0.38);
      background: rgba(95, 212, 255, 0.12);
    }
    a.manual-link.github-link {
      color: #cbd5e1;
      border-color: #263449;
      background: rgba(255, 255, 255, 0.03);
    }
    a.manual-link.github-link:hover {
      color: #ffffff;
      border-color: rgba(95, 212, 255, 0.38);
      background: rgba(95, 212, 255, 0.12);
    }
    #canvas-wrap {
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      width: 100%;
      height: calc(100vh - 28px);
      height: calc(100dvh - 28px - env(safe-area-inset-top, 0px));
      padding-right: env(safe-area-inset-right, 0px);
      padding-bottom: env(safe-area-inset-bottom, 0px);
      padding-left: env(safe-area-inset-left, 0px);
      overflow: hidden;
    }
    canvas#nmr_canvas {
      display: block;
      width: 100%;
      height: 100%;
      outline: none;
    }
    #nmr_loading {
      position: fixed;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 14px;
      padding: 24px;
      overflow-y: auto;
      -webkit-overflow-scrolling: touch;
      background: var(--bg);
      z-index: 10;
      text-align: center;
    }
    .progress-track {
      width: min(320px, 78vw);
      height: 6px;
      border-radius: 999px;
      background: rgba(95, 212, 255, 0.14);
      overflow: hidden;
      border: 1px solid rgba(95, 212, 255, 0.2);
    }
    .progress-fill {
      width: 0%;
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #38bdf8, #5fd4ff);
      transition: width 120ms ease-out;
    }
    .progress-meta {
      font-size: 12px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      min-height: 16px;
    }
    #fallback {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: flex-start;
      overflow-y: auto;
      -webkit-overflow-scrolling: touch;
      padding: 16px;
      padding-bottom: calc(16px + env(safe-area-inset-bottom, 0px));
      background: var(--bg);
      z-index: 15;
      touch-action: pan-y;
      -webkit-user-select: text;
      user-select: text;
    }
    #fallback[hidden] {
      display: none;
    }
    .spinner {
      width: 36px;
      height: 36px;
      border: 3px solid rgba(95, 212, 255, 0.22);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.85s linear infinite;
    }
    @keyframes spin {
      to { transform: rotate(360deg); }
    }
    .status-card {
      margin: auto 0;
      width: 100%;
      max-width: 600px;
      background: #151e2b;
      border: 1px solid var(--bar-border);
      border-radius: 10px;
      padding: 18px 20px;
      line-height: 1.55;
      font-size: 13.5px;
      color: var(--text);
      text-align: left;
    }
    .status-card h2 {
      margin: 0 0 8px 0;
      font-size: 16px;
      color: #ffffff;
    }
    .status-card code {
      background: rgba(255, 255, 255, 0.08);
      padding: 2px 6px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      overflow-wrap: anywhere;
    }
    .status-card p {
      margin: 8px 0;
      color: var(--muted);
    }
    .status-card .hint-line {
      font-size: 12.5px;
      color: var(--text);
    }
    @media (max-width: 680px) {
      header.demo-bar {
        min-height: calc(28px + env(safe-area-inset-top, 0px));
        gap: 6px;
        padding-right: calc(8px + env(safe-area-inset-right, 0px));
        padding-left: calc(8px + env(safe-area-inset-left, 0px));
        font-size: 11px;
      }
      #canvas-wrap {
        height: calc(100vh - 28px);
        height: calc(100dvh - 28px - env(safe-area-inset-top, 0px));
      }
      .demo-brand {
        gap: 6px;
      }
      .demo-actions {
        gap: 5px;
      }
      .cap-badge {
        padding: 1px 6px;
        font-size: 10px;
      }
      a.manual-link {
        padding: 2px 7px;
        font-size: 11px;
      }
      .status-card {
        padding: 14px 16px;
        font-size: 13px;
      }
    }
  </style>
</head>
<body>
  <header class="demo-bar">
    <div class="demo-brand">
      <span class="preset-note" title="Preloaded in-memory synthetic demonstration datasets (not cold empirical measurements)">Synthetic Ubiquitin Demo Suite &middot; In-Memory Synthetic 2D/3D, 1D, DOSY &amp; Metabolomics</span>
    </div>
    <div class="demo-actions">
      <span id="gpu_cap_badge" class="cap-badge">Checking GPU&hellip;</span>
      <a class="manual-link" href="../index.html">Manual</a>
      <a class="manual-link github-link" href="https://github.com/debsahu/ferric" target="_blank" rel="noopener noreferrer">GitHub</a>
    </div>
  </header>

  <main id="canvas-wrap" class="canvas-stage">
    <div id="nmr_loading" role="status">
      <div id="nmr_spinner" class="spinner"></div>
      <div id="nmr_status_box" style="font-size: 14px; letter-spacing: 0.01em;">
        Initializing <strong>FERRIC</strong> WebAssembly + WebGPU Workbench&hellip;
      </div>
      <div class="progress-track" aria-hidden="true">
        <div id="nmr_progress_fill" class="progress-fill"></div>
      </div>
      <div id="nmr_progress_meta" class="progress-meta">Preparing WebAssembly module&hellip;</div>
    </div>
    <div id="fallback" role="alert" hidden></div>
    <canvas id="nmr_canvas"></canvas>
  </main>

  <script type="module">
    const badgeEl = document.getElementById("gpu_cap_badge");
    const loadingEl = document.getElementById("nmr_loading");
    const fallbackEl = document.getElementById("fallback");

    function hasWebGL2() {
      try {
        const probe = document.createElement("canvas");
        return Boolean(probe.getContext("webgl2"));
      } catch (_) {
        return false;
      }
    }

    async function detectCapabilities() {
      const webgl2 = hasWebGL2();
      if (typeof navigator !== "undefined" && "gpu" in navigator && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            return { webgpu: true, webgl2, detail: "WebGPU Ready" };
          }
          return { webgpu: false, webgl2, detail: "No WebGPU" };
        } catch (_) {
          return { webgpu: false, webgl2, detail: "WebGPU Blocked" };
        }
      }
      return { webgpu: false, webgl2, detail: webgl2 ? "WebGL2 Only" : "No WebGPU" };
    }

    function showBanner(title, paragraphsHtml, badgeText, badgeClass) {
      if (badgeEl) {
        badgeEl.textContent = badgeText;
        badgeEl.className = "cap-badge " + badgeClass;
      }
      if (loadingEl) {
        loadingEl.style.display = "none";
      }
      if (fallbackEl) {
        fallbackEl.innerHTML =
          '<div class="status-card">' +
          "<h2>" + title + "</h2>" +
          paragraphsHtml +
          '<p style="margin-top:14px"><a class="manual-link" href="../index.html">&larr; Return to Documentation Manual</a></p>' +
          "</div>";
        fallbackEl.hidden = false;
      }
    }

    async function bootDemo() {
      const caps = await detectCapabilities();
      if (!caps.webgpu && !caps.webgl2) {
        const glNote =
          "Neither <code>WebGPU</code> (<code>navigator.gpu</code>) nor <code>WebGL2</code> could be initialized in this browser context.";
        showBanner(
          "WebGPU or WebGL2 Adapter Required for Browser Workbench",
          "<p>" + glNote + "</p>" +
          '<p class="hint-line"><strong>iOS / iPadOS 18+ Safari:</strong> Settings &rarr; Apps &rarr; Safari &rarr; Advanced &rarr; Feature Flags &rarr; enable <code>WebGPU</code>.</p>' +
          '<p class="hint-line"><strong>Android 12+ Chrome 121+:</strong> Enabled by default on supported GPUs (or toggle <code>chrome://flags/#enable-unsafe-webgpu</code>).</p>' +
          '<p class="hint-line"><strong>Desktop / Linux:</strong> Chrome / Edge 113+, Safari 18+, or Firefox with WebGL2/WebGPU enabled, or run <code>cargo run --release -p nmr-gui --bin ferric-gui</code>.</p>',
          caps.detail,
          "err"
        );
        return;
      }

      const statusBoxEl = document.getElementById("nmr_status_box");
      if (caps.webgpu) {
        if (badgeEl) {
          badgeEl.textContent = "WebGPU Ready";
          badgeEl.className = "cap-badge ok";
        }
      } else {
        if (badgeEl) {
          badgeEl.textContent = "WebGL2 Mode";
          badgeEl.className = "cap-badge warn";
          badgeEl.title =
            "WebGL2 compatibility mode: 1D processing, Small Molecule, Dynamics, Metabolomics & tables active; WebGPU-only 2D GPU contour and 3D ribbon shaders disabled";
        }
        if (statusBoxEl) {
          statusBoxEl.innerHTML =
            "Initializing <strong>FERRIC</strong> WebAssembly (WebGL2 Compatibility Mode)&hellip;";
        }
      }

      const bundlePath = "./ferric" + "_gui.js";
      const wasmPath = "./ferric" + "_gui_bg.wasm";
      const WASM_UNCOMPRESSED_BYTES = 0 /* __FERRIC_WASM_BYTES__ */;
      const progressFillEl = document.getElementById("nmr_progress_fill");
      const progressMetaEl = document.getElementById("nmr_progress_meta");

      function updateWasmProgress(loadedBytes, totalBytes) {
        const loadedMb = loadedBytes / (1024 * 1024);
        if (totalBytes > 0) {
          const effTotal = Math.max(totalBytes, loadedBytes);
          const pct = Math.min(100, Math.round((loadedBytes / effTotal) * 100));
          const totalMb = effTotal / (1024 * 1024);
          if (progressFillEl) progressFillEl.style.width = pct + "%";
          if (progressMetaEl) {
            progressMetaEl.textContent =
              loadedMb.toFixed(1) + " / " + totalMb.toFixed(1) + " MB (" + pct + "%)";
          }
        } else {
          if (progressFillEl) progressFillEl.style.width = "35%";
          if (progressMetaEl) {
            progressMetaEl.textContent = loadedMb.toFixed(1) + " MB downloaded";
          }
        }
      }

      async function fetchWasmWithProgress(url) {
        const resp = await fetch(url);
        if (!resp.ok) {
          throw new Error("HTTP " + resp.status + " fetching " + url);
        }
        const encoding = (resp.headers.get("content-encoding") || "").trim();
        const totalHeader = resp.headers.get("content-length");
        const headerBytes = !encoding && totalHeader ? parseInt(totalHeader, 10) || 0 : 0;
        const totalBytes = WASM_UNCOMPRESSED_BYTES > 0 ? WASM_UNCOMPRESSED_BYTES : headerBytes;
        if (!resp.body || typeof resp.body.getReader !== "function") {
          const buf = await resp.arrayBuffer();
          updateWasmProgress(buf.byteLength, totalBytes || buf.byteLength);
          return new Uint8Array(buf);
        }
        const reader = resp.body.getReader();
        const chunks = [];
        let loadedBytes = 0;
        updateWasmProgress(0, totalBytes);
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            chunks.push(value);
            loadedBytes += value.byteLength;
            updateWasmProgress(loadedBytes, totalBytes);
          }
        }
        const merged = new Uint8Array(loadedBytes);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.byteLength;
        }
        updateWasmProgress(loadedBytes, totalBytes || loadedBytes);
        return merged;
      }

      try {
        const wasmModule = await import(bundlePath);
        if (typeof wasmModule.default === "function") {
          let wasmBytes = null;
          try {
            wasmBytes = await fetchWasmWithProgress(wasmPath);
          } catch (_) {
            wasmBytes = null;
          }
          if (wasmBytes) {
            if (progressMetaEl) {
              progressMetaEl.textContent = "Starting WebGPU workbench\u2026";
            }
            await wasmModule.default({ module_or_path: wasmBytes });
          } else {
            await wasmModule.default();
          }
        }
      } catch (err) {
        const msg = err && err.message ? String(err.message) : String(err);
        showBanner(
          "WebAssembly Demo Bundle Not Found or Failed to Load",
          "<p>A compatible GPU context was detected, but <code>ferric_gui.js</code> / <code>ferric_gui_bg.wasm</code> failed to load or is not built into this directory yet.</p>" +
          "<p>Build the release <code>wasm32-unknown-unknown</code> bundle locally with:</p>" +
          "<p><code>bash scripts/build_web_demo.sh --out target/manual/demo</code></p>" +
          "<p style=\"font-size:12px\">Detail: <code>" + msg.replace(/[<>&]/g, "") + "</code></p>",
          "Bundle Error",
          "warn"
        );
      }
    }

    if (loadingEl) {
      bootDemo();
    }
  </script>
</body>
</html>
DEMO_EOF
}

validate_demo_shells() {
  local tmp_expected
  tmp_expected="$(mktemp)"
  render_demo_shell_html > "$tmp_expected"
  if ! diff -u "$tmp_expected" "$DEMO_HTML" >/dev/null; then
    echo "error: docs/demo/index.html is out of sync with render_demo_shell_html in scripts/build_web_demo.sh" >&2
    diff -u "$tmp_expected" "$DEMO_HTML" >&2 || true
    rm -f "$tmp_expected"
    exit 1
  fi
  rm -f "$tmp_expected"

  python3 - "$DEMO_HTML" "$TRUNK_HTML" <<'PY'
import sys
from pathlib import Path

demo_text = Path(sys.argv[1]).read_text(encoding="utf-8")
trunk_text = Path(sys.argv[2]).read_text(encoding="utf-8")

shared_tokens = [
    'name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover"',
    "viewport-fit=cover",
    'name="theme-color" content="#0e131b"',
    'name="mobile-web-app-capable" content="yes"',
    'name="apple-mobile-web-app-capable" content="yes"',
    "100vh",
    "100dvh",
    "env(safe-area-inset-top",
    "env(safe-area-inset-right",
    "env(safe-area-inset-bottom",
    "env(safe-area-inset-left",
    "touch-action: none;",
    "-webkit-user-select: none;",
    "user-select: none;",
    "-webkit-touch-callout: none;",
    "overscroll-behavior: none;",
    "#canvas-wrap",
    'id="canvas-wrap"',
    'id="nmr_canvas"',
    'id="nmr_loading"',
]

forbidden_wcag_tokens = [
    "user-scalable=no",
    "maximum-scale=1.0",
]

errors = []
for label, doc in (("docs/demo/index.html", demo_text), ("crates/nmr-gui/index.html", trunk_text)):
    for tok in shared_tokens:
        if tok not in doc:
            errors.append(f"{label}: missing required mobile WebGPU token {tok!r}")
    for bad in forbidden_wcag_tokens:
        if bad in doc:
            errors.append(f"{label}: forbidden WCAG 1.4.4 zoom-blocking viewport token {bad!r}")
    if doc.find("100vh") > doc.find("100dvh"):
        errors.append(f"{label}: 100vh fallback must precede 100dvh")

demo_only_tokens = [
    "header.demo-bar",
    "Synthetic Ubiquitin Demo Suite",
    "@media (max-width: 680px)",
    "#fallback",
    'id="fallback"',
    "overflow-y: auto;",
    "-webkit-overflow-scrolling: touch;",
    "Feature Flags",
    "Chrome 121+",
    ">Manual<",
    ">GitHub<",
]
for tok in demo_only_tokens:
    if tok not in demo_text:
        errors.append(f"docs/demo/index.html: missing required demo-shell token {tok!r}")

if errors:
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    sys.exit(1)
PY
}

validate_demo_shells

WB_LOCK_VERSION="$(python3 - "$REPO_ROOT/Cargo.lock" <<'PY'
import re, sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r'\[\[package\]\]\s+name\s*=\s*"wasm-bindgen"\s+version\s*=\s*"([^"]+)"', text)
if not m:
    sys.exit(1)
print(m.group(1))
PY
)"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[web-demo] Checking crates/nmr-gui for wasm32-unknown-unknown (release-wasm, lazy models, wasm-bindgen $WB_LOCK_VERSION)..."
  cargo check --manifest-path "$REPO_ROOT/Cargo.toml" --profile release-wasm --no-default-features -p nmr-gui --target wasm32-unknown-unknown
  mkdir -p "$OUT_DIR"
  render_demo_shell_html > "$OUT_DIR/index.html"
  echo "[web-demo] Check-only passed -> $(basename "$OUT_DIR")/index.html"
  exit 0
fi

ensure_wasm_bindgen_cli() {
  local have_ver=""
  if command -v wasm-bindgen >/dev/null 2>&1; then
    have_ver="$(wasm-bindgen --version | awk '{print $2}')"
  fi
  if [[ "$have_ver" == "$WB_LOCK_VERSION" ]]; then
    return 0
  fi
  if [[ "$INSTALL_CLI" -eq 0 ]]; then
    echo "error: wasm-bindgen-cli $WB_LOCK_VERSION is required (found '${have_ver:-none}')." >&2
    echo "hint: re-run with --install-cli or run: cargo install --locked wasm-bindgen-cli --version $WB_LOCK_VERSION" >&2
    exit 1
  fi
  echo "[web-demo] Installing wasm-bindgen-cli $WB_LOCK_VERSION..."
  cargo install --locked wasm-bindgen-cli --version "$WB_LOCK_VERSION"
}

ensure_wasm_bindgen_cli

echo "[web-demo] Building nmr-gui (release-wasm, lazy models, wasm32-unknown-unknown)..."
cargo build --manifest-path "$REPO_ROOT/Cargo.toml" --profile release-wasm --no-default-features -p nmr-gui --target wasm32-unknown-unknown

WASM_BIN="$TARGET_DIR/wasm32-unknown-unknown/release-wasm/ferric-gui.wasm"
if [[ ! -f "$WASM_BIN" ]]; then
  WASM_BIN="$TARGET_DIR/wasm32-unknown-unknown/release-wasm/nmrassign-gui.wasm"
fi
if [[ ! -f "$WASM_BIN" ]]; then
  echo "error: expected compiled WASM binary at ferric-gui.wasm (or fallback nmrassign-gui.wasm)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "[web-demo] Generating JS/WASM web bindings via wasm-bindgen $WB_LOCK_VERSION..."
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir "$OUT_DIR" \
  --out-name ferric_gui \
  "$WASM_BIN"

echo "[web-demo] Staging lazy-loadable ML/HOSE models into models/..."
MODEL_SRC_DIR="$REPO_ROOT/crates/nmr-core/data"
MODEL_OUT_DIR="$OUT_DIR/models"
mkdir -p "$MODEL_OUT_DIR"
MODEL_FILES=(
  "nmr_gnn_v2.bin"
  "nmr_hose_v2.onmr"
  "nmr_train_scaffolds_v2.bin"
  "nmr_familiarity_v1.bin"
  "nmr_gnn_19f_v1.bin"
  "nmr_gnn_31p_v1.bin"
  "nmr_gnn_11b_v1.bin"
  "nmr_gnn_29si_v1.bin"
)
for mf in "${MODEL_FILES[@]}"; do
  if [[ ! -s "$MODEL_SRC_DIR/$mf" ]]; then
    echo "error: missing or empty model asset $mf" >&2
    exit 1
  fi
  cp "$MODEL_SRC_DIR/$mf" "$MODEL_OUT_DIR/$mf"
done

python3 - "$MODEL_OUT_DIR" "${MODEL_FILES[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path

model_dir = Path(sys.argv[1])
files = sys.argv[2:]
entries = []
for name in files:
    path = model_dir / name
    data = path.read_bytes()
    entries.append({
        "filename": name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    })
manifest = {"schema": "ferric-web-models-v1", "models": entries}
(model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

RAW_BYTES="$(wc -c < "$OUT_DIR/ferric_gui_bg.wasm" | tr -d ' ')"
render_demo_shell_html | python3 -c "
import sys
html = sys.stdin.read()
placeholder = 'const WASM_UNCOMPRESSED_BYTES = 0 /* __FERRIC_WASM_BYTES__ */;'
replacement = 'const WASM_UNCOMPRESSED_BYTES = ${RAW_BYTES};'
if placeholder not in html:
    sys.exit('error: missing WASM_UNCOMPRESSED_BYTES placeholder in demo HTML')
sys.stdout.write(html.replace(placeholder, replacement, 1))
" > "$OUT_DIR/index.html"
cp "$REPO_ROOT/docs/assets/brand/favicon.svg" "$OUT_DIR/favicon.svg"
cp "$REPO_ROOT/docs/assets/brand/favicon-32.png" "$OUT_DIR/favicon-32.png"
mkdir -p "$OUT_DIR/LICENSES"
cp "$REPO_ROOT/LICENSE" "$OUT_DIR/LICENSE"
cp "$REPO_ROOT/THIRD_PARTY.md" "$OUT_DIR/THIRD_PARTY.md"
cp "$REPO_ROOT/LICENSES/Apache-2.0.txt" "$OUT_DIR/LICENSES/Apache-2.0.txt"
touch "$OUT_DIR/.nojekyll"

for expected in "index.html" "ferric_gui.js" "ferric_gui_bg.wasm" "models/manifest.json" "LICENSE" "THIRD_PARTY.md" "LICENSES/Apache-2.0.txt"; do
  if [[ ! -s "$OUT_DIR/$expected" ]]; then
    echo "error: missing or empty output artifact $expected" >&2
    exit 1
  fi
done
for mf in "${MODEL_FILES[@]}"; do
  if [[ ! -s "$MODEL_OUT_DIR/$mf" ]]; then
    echo "error: missing or empty staged model models/$mf" >&2
    exit 1
  fi
done

GZIP_BYTES="$(gzip -c "$OUT_DIR/ferric_gui_bg.wasm" | wc -c | tr -d ' ')"
echo "[web-demo] Built zero-install WebGPU demo bundle in $(basename "$OUT_DIR")/ (ferric_gui_bg.wasm: ${RAW_BYTES} bytes raw, ${GZIP_BYTES} bytes gzip)"
