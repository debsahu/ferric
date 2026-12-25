//! Lazy on-demand ML/HOSE model loader for `wasm32` builds without `embedded-models`,
//! plus shared centered loading overlay and non-blocking corner model-download notice helpers.
//!
//! Provenance: Original clean-room Rust module using the standard browser Fetch API
//! (`ReadableStream` streaming with `arrayBuffer` fallback), `manifest.json` SHA-256
//! verification / cache-busting, and `egui::Area` layouts. On native desktop/CLI and
//! default `embedded-models` builds, all model-ensure calls are instant no-ops with
//! zero network traffic.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use eframe::egui;
use nmr_core::chem_analyt::heteronuclei_nmrexp::HeteroNucleus;
use nmr_core::chem_render::RenderScene;

/// Known uncompressed byte sizes for staged model files (fallback when `manifest.json`
/// is unavailable, preventing gzip `Content-Length` from distorting progress percentages).
pub const KNOWN_MODEL_BYTES: &[(&str, u64)] = &[
    ("nmr_gnn_v2.bin", 5_429_070),
    ("nmr_hose_v2.onmr", 2_003_464),
    ("nmr_train_scaffolds_v2.bin", 59_872),
    ("nmr_gnn_19f_v1.bin", 1_637_213),
    ("nmr_gnn_31p_v1.bin", 1_208_859),
    ("nmr_gnn_11b_v1.bin", 924_442),
    ("nmr_gnn_29si_v1.bin", 533_572),
];

/// Look up the fallback uncompressed byte size for a model filename.
pub fn known_model_uncompressed_bytes(filename: &str) -> Option<u64> {
    KNOWN_MODEL_BYTES
        .iter()
        .find(|&&(name, _)| name == filename)
        .map(|&(_, bytes)| bytes)
}

/// Parsed entry from `./models/manifest.json` (`ferric-web-models-v1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelManifestEntry {
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
}

impl ModelManifestEntry {
    /// Short 8-char hash suffix used for URL cache-busting (`?v=<sha8>`).
    pub fn short_version(&self) -> &str {
        let end = self.sha256.len().min(8);
        &self.sha256[..end]
    }
}

/// Parse `./models/manifest.json` into a filename-keyed map.
pub fn parse_model_manifest(bytes: &[u8]) -> Result<BTreeMap<String, ModelManifestEntry>, String> {
    let val: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid manifest JSON: {e}"))?;
    let arr = val
        .get("models")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "manifest missing 'models' array".to_string())?;
    let mut out = BTreeMap::new();
    for item in arr {
        let Some(filename) = item.get("filename").and_then(|v| v.as_str()) else {
            continue;
        };
        let size = item.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        let sha256 = item
            .get("sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        out.insert(
            filename.to_string(),
            ModelManifestEntry {
                filename: filename.to_string(),
                bytes: size,
                sha256,
            },
        );
    }
    Ok(out)
}

/// Build a relative model URL with optional `?v=<sha8>` cache-busting query string.
pub fn model_fetch_url(filename: &str, manifest_entry: Option<&ModelManifestEntry>) -> String {
    match manifest_entry.map(ModelManifestEntry::short_version) {
        Some(v) if !v.is_empty() => format!("./models/{filename}?v={v}"),
        _ => format!("./models/{filename}"),
    }
}

/// Verify downloaded model bytes against an optional manifest SHA-256 hex digest.
pub fn verify_manifest_sha256(
    filename: &str,
    bytes: &[u8],
    manifest_entry: Option<&ModelManifestEntry>,
) -> Result<(), String> {
    let Some(entry) = manifest_entry else {
        return Ok(());
    };
    if entry.sha256.is_empty() {
        return Ok(());
    }
    let actual = nmr_core::torsion_db::sha256_hex(bytes).to_ascii_lowercase();
    if actual != entry.sha256 {
        return Err(format!("stale or corrupted {filename} (manifest mismatch)"));
    }
    Ok(())
}

/// Response returned by [`render_centered_loading_overlay`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadingOverlayResponse {
    pub cancelled: bool,
}

/// Render a viewport-centered modal loading card (`egui::Align2::CENTER_CENTER`,
/// `egui::Order::Foreground`) with a subtle full-screen backdrop dim, centered spinner,
/// bold title, detail line, optional warning/note line, optional progress bar, and
/// optional Cancel button.
#[allow(clippy::too_many_arguments)]
pub fn render_centered_loading_overlay(
    ctx: &egui::Context,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    title: &str,
    detail: &str,
    note: Option<&str>,
    progress: Option<f32>,
    cancel_label: Option<&str>,
    cancel_enabled: bool,
) -> LoadingOverlayResponse {
    let mut cancelled = false;
    let base_id = egui::Id::unique(id_salt);
    let screen_rect = ctx.content_rect();

    // Subtle non-blocking backdrop tint behind the centered card.
    egui::Area::new(base_id.with("backdrop"))
        .order(egui::Order::Middle)
        .fixed_pos(screen_rect.min)
        .interactable(false)
        .show(ctx, |ui| {
            let painter = ui.painter();
            painter.rect_filled(screen_rect, 0.0, egui::Color32::from_black_alpha(96));
        });

    let card_fill = egui::Color32::from_rgba_unmultiplied(18, 25, 36, 245);
    let card_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 76, 104));
    let title_color = egui::Color32::from_rgb(240, 246, 255);
    let detail_color = egui::Color32::from_rgb(174, 193, 218);
    let note_color = egui::Color32::from_rgb(245, 196, 81);
    let card_w = (screen_rect.width() - 48.0).clamp(240.0, 380.0);
    let inner_w = (card_w - 48.0).max(180.0);

    egui::Area::new(base_id.with("card"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(card_fill)
                .stroke(card_stroke)
                .corner_radius(egui::CornerRadius::same(10))
                .inner_margin(egui::Margin::symmetric(24, 20))
                .shadow(egui::Shadow {
                    offset: [0, 8],
                    blur: 24,
                    spread: 2,
                    color: egui::Color32::from_black_alpha(120),
                })
                .show(ui, |ui| {
                    ui.set_width(inner_w);
                    ui.vertical_centered(|ui| {
                        ui.add(egui::Spinner::new().size(28.0));
                        ui.add_space(10.0);
                        ui.label(
                            egui::RichText::new(title)
                                .strong()
                                .size(14.5)
                                .color(title_color),
                        );
                        if !detail.is_empty() {
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new(detail).size(12.0).color(detail_color));
                        }
                        if let Some(frac) = progress {
                            ui.add_space(10.0);
                            let clamped = frac.clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(clamped)
                                    .desired_width(inner_w)
                                    .show_percentage(),
                            );
                        }
                        if let Some(note_text) = note {
                            ui.add_space(8.0);
                            ui.label(egui::RichText::new(note_text).size(11.5).color(note_color));
                        }
                        if let Some(btn_label) = cancel_label {
                            ui.add_space(12.0);
                            if ui
                                .add_enabled(cancel_enabled, egui::Button::new(btn_label))
                                .clicked()
                            {
                                cancelled = true;
                            }
                        }
                    });
                });
        });

    LoadingOverlayResponse { cancelled }
}

/// Identifies a lazy-loadable model group fetched on demand in `wasm32` builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WebModelKey {
    /// Core 1H/13C predictor bundle (`nmr_gnn_v2.bin`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`).
    SmallMoleculeSuite,
    /// `19F` heteronuclear `NMRexp` GNN bundle (`nmr_gnn_19f_v1.bin`).
    HeteroF19,
    /// `31P` heteronuclear `NMRexp` GNN bundle (`nmr_gnn_31p_v1.bin`).
    HeteroP31,
    /// `11B` heteronuclear `NMRexp` GNN bundle (`nmr_gnn_11b_v1.bin`).
    HeteroB11,
    /// `29Si` heteronuclear `NMRexp` GNN bundle (`nmr_gnn_29si_v1.bin`).
    HeteroSi29,
}

impl WebModelKey {
    pub const fn from_hetero(nucleus: HeteroNucleus) -> Self {
        match nucleus {
            HeteroNucleus::F19 => Self::HeteroF19,
            HeteroNucleus::P31 => Self::HeteroP31,
            HeteroNucleus::B11 => Self::HeteroB11,
            HeteroNucleus::Si29 => Self::HeteroSi29,
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::SmallMoleculeSuite => "Small-Molecule NMR Models",
            Self::HeteroF19 => "19F NMRexp GNN Model",
            Self::HeteroP31 => "31P NMRexp GNN Model",
            Self::HeteroB11 => "11B NMRexp GNN Model",
            Self::HeteroSi29 => "29Si NMRexp GNN Model",
        }
    }
}

/// Concise, user-readable failure message (never embeds raw 64-character SHA digests).
pub fn short_failure_summary(key: WebModelKey, err: &str) -> String {
    let cancelled = err.to_ascii_lowercase().contains("cancelled");
    match (key, cancelled) {
        (WebModelKey::SmallMoleculeSuite, true) => {
            "Model download cancelled — showing rule-based shifts".to_string()
        }
        (WebModelKey::SmallMoleculeSuite, false) => {
            "Model download failed — showing rule-based shifts".to_string()
        }
        (_, true) => format!(
            "{} cancelled — showing rule-based estimates",
            key.display_label()
        ),
        (_, false) => format!(
            "{} failed — showing rule-based estimates",
            key.display_label()
        ),
    }
}

/// Current lifecycle state of a lazy-loaded web model group.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WebModelLoadState {
    #[default]
    Idle,
    Downloading {
        label: String,
        loaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    Ready,
    Failed(String),
}

/// Completion notification emitted when a background web model download finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebModelCompletionEvent {
    pub key: WebModelKey,
    pub ok: bool,
    pub detail: Option<String>,
}

/// Returns `true` when compiled for `wasm32` without `embedded-models`.
pub const fn is_lazy_web_build() -> bool {
    cfg!(all(
        target_arch = "wasm32",
        not(feature = "embedded-models")
    ))
}

/// Thread-safe / wasm-safe manager coordinating lazy model fetches, cancellation, retries,
/// and non-blocking UI progress notices.
#[derive(Clone, Default)]
pub struct WebModelManager {
    states: Arc<Mutex<BTreeMap<WebModelKey, WebModelLoadState>>>,
    completions: Arc<Mutex<Vec<WebModelCompletionEvent>>>,
    cancel_flags: Arc<Mutex<BTreeMap<WebModelKey, Arc<AtomicBool>>>>,
}

impl WebModelManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self, key: WebModelKey) -> WebModelLoadState {
        if !is_lazy_web_build() {
            return WebModelLoadState::Ready;
        }
        self.states
            .lock()
            .ok()
            .and_then(|m| m.get(&key).cloned())
            .unwrap_or(WebModelLoadState::Idle)
    }

    /// Returns the first actively downloading model group for displaying a corner notice.
    pub fn active_download(&self) -> Option<(WebModelKey, String, u64, Option<u64>)> {
        let map = self.states.lock().ok()?;
        for (&key, st) in map.iter() {
            if let WebModelLoadState::Downloading {
                label,
                loaded_bytes,
                total_bytes,
            } = st
            {
                return Some((key, label.clone(), *loaded_bytes, *total_bytes));
            }
        }
        None
    }

    /// Returns all model groups currently in a failed/cancelled state awaiting Retry or Dismiss.
    pub fn failed_models(&self) -> Vec<(WebModelKey, String)> {
        let Ok(map) = self.states.lock() else {
            return Vec::new();
        };
        map.iter()
            .filter_map(|(&key, st)| match st {
                WebModelLoadState::Failed(msg) => Some((key, msg.clone())),
                _ => None,
            })
            .collect()
    }

    /// Cancel an active model download cleanly.
    pub fn cancel_download(&self, key: WebModelKey) {
        if let Ok(flags) = self.cancel_flags.lock() {
            if let Some(flag) = flags.get(&key) {
                flag.store(true, Ordering::Relaxed);
            }
        }
        if let Ok(mut map) = self.states.lock() {
            if matches!(map.get(&key), Some(WebModelLoadState::Downloading { .. })) {
                map.insert(
                    key,
                    WebModelLoadState::Failed("Download cancelled".to_string()),
                );
            }
        }
    }

    /// Dismiss a failed/cancelled notice (leaves rule-based estimates active until explicit Retry).
    pub fn dismiss_failure(&self, key: WebModelKey) {
        if let Ok(mut map) = self.states.lock() {
            if matches!(map.get(&key), Some(WebModelLoadState::Failed(_))) {
                map.remove(&key);
            }
        }
    }

    /// Drain completion events emitted since the previous frame.
    pub fn drain_completions(&self) -> Vec<WebModelCompletionEvent> {
        let Ok(mut q) = self.completions.lock() else {
            return Vec::new();
        };
        std::mem::take(&mut *q)
    }

    /// Inject a completion event (used by integration/unit tests verifying host refresh logic).
    #[doc(hidden)]
    pub fn inject_completion_event(&self, event: WebModelCompletionEvent) {
        if let Ok(mut q) = self.completions.lock() {
            q.push(event);
        }
    }

    /// Ensure the 1H/13C GNN + HOSE + training scaffold models are loaded (no-op unless
    /// compiled for `wasm32` without `embedded-models`).
    pub fn ensure_small_molecule_models(&self, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            self.start_if_idle(WebModelKey::SmallMoleculeSuite, ctx);
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = ctx;
        }
    }

    /// Ensure the `NMRexp` GNN bundle for a specific heteronucleus is loaded (no-op unless
    /// compiled for `wasm32` without `embedded-models`).
    pub fn ensure_hetero_model(&self, nucleus: HeteroNucleus, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            self.start_if_idle(WebModelKey::from_hetero(nucleus), ctx);
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = (nucleus, ctx);
        }
    }

    /// Inspect a SMILES string and lazily fetch only heteronucleus models for elements present.
    pub fn ensure_hetero_models_for_smiles(&self, smiles: &str, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            if let Ok(mol) = nmr_core::chem_analyt::AnalytMol::from_smiles(smiles.trim()) {
                for nuc in
                    detect_hetero_nuclei_in_symbols(mol.atoms.iter().map(|a| a.element.as_str()))
                {
                    self.ensure_hetero_model(nuc, ctx);
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = (smiles, ctx);
        }
    }

    /// Inspect a 2D chemical [`RenderScene`] and lazily fetch only heteronucleus models for
    /// elements present.
    pub fn ensure_hetero_models_for_scene(&self, scene: &RenderScene, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            for nuc in detect_hetero_nuclei_in_symbols(scene.atoms.iter().map(|a| a.label.as_str()))
            {
                self.ensure_hetero_model(nuc, ctx);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = (scene, ctx);
        }
    }

    /// Retry downloading a previously failed/cancelled model group.
    pub fn retry_model(&self, key: WebModelKey, ctx: &egui::Context) {
        if let Ok(mut map) = self.states.lock() {
            if matches!(map.get(&key), Some(WebModelLoadState::Failed(_))) {
                map.insert(key, WebModelLoadState::Idle);
            }
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            self.start_if_idle(key, ctx);
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = ctx;
        }
    }

    /// Format byte counts compactly as `X.X MB` or `X.X / Y.Y MB`, clamping total >= loaded
    /// so compressed streams never display misleading values like `17.1 / 6.8 MB`.
    pub fn format_download_detail(loaded_bytes: u64, total_bytes: Option<u64>) -> String {
        let loaded_mb = loaded_bytes as f64 / (1024.0 * 1024.0);
        match total_bytes {
            Some(total) if total > 0 => {
                let eff_total = total.max(loaded_bytes);
                let total_mb = eff_total as f64 / (1024.0 * 1024.0);
                format!("{loaded_mb:.1} / {total_mb:.1} MB")
            }
            _ => format!("{loaded_mb:.1} MB"),
        }
    }

    #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
    fn start_if_idle(&self, key: WebModelKey, ctx: &egui::Context) {
        if is_key_already_registered(key) {
            if let Ok(mut map) = self.states.lock() {
                map.insert(key, WebModelLoadState::Ready);
            }
            return;
        }
        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let Ok(mut map) = self.states.lock() else {
                return;
            };
            match map.get(&key) {
                Some(WebModelLoadState::Downloading { .. })
                | Some(WebModelLoadState::Ready)
                | Some(WebModelLoadState::Failed(_)) => return,
                Some(WebModelLoadState::Idle) | None => {
                    map.insert(
                        key,
                        WebModelLoadState::Downloading {
                            label: key.display_label().to_string(),
                            loaded_bytes: 0,
                            total_bytes: None,
                        },
                    );
                }
            }
        }
        if let Ok(mut flags) = self.cancel_flags.lock() {
            flags.insert(key, Arc::clone(&cancel_flag));
        }
        let mgr = self.clone();
        let egui_ctx = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = fetch_and_register_key(&mgr, key, &egui_ctx, &cancel_flag).await;
            if let Ok(mut flags) = mgr.cancel_flags.lock() {
                flags.remove(&key);
            }
            match result {
                Ok(()) => {
                    if let Ok(mut map) = mgr.states.lock() {
                        map.insert(key, WebModelLoadState::Ready);
                    }
                    if let Ok(mut q) = mgr.completions.lock() {
                        q.push(WebModelCompletionEvent {
                            key,
                            ok: true,
                            detail: None,
                        });
                    }
                }
                Err(msg) => {
                    let short = short_failure_summary(key, &msg);
                    if let Ok(mut map) = mgr.states.lock() {
                        map.insert(key, WebModelLoadState::Failed(short.clone()));
                    }
                    if let Ok(mut q) = mgr.completions.lock() {
                        q.push(WebModelCompletionEvent {
                            key,
                            ok: false,
                            detail: Some(short),
                        });
                    }
                }
            }
            egui_ctx.request_repaint();
        });
    }
}

/// Render a non-blocking bottom-right notice card for active lazy model downloads (with Cancel)
/// and failed/cancelled downloads (with persistent concise warning, Retry, and Dismiss).
pub fn render_web_model_corner_notice(ctx: &egui::Context, mgr: &WebModelManager) {
    let active = mgr.active_download();
    let failed = mgr.failed_models();
    if active.is_none() && failed.is_empty() {
        return;
    }

    let screen_rect = ctx.content_rect();
    let card_w = (screen_rect.width() - 32.0).clamp(240.0, 320.0);
    let inner_w = (card_w - 28.0).max(190.0);
    let card_fill = egui::Color32::from_rgba_unmultiplied(18, 25, 36, 240);
    let title_col = egui::Color32::from_rgb(240, 246, 255);
    let detail_col = egui::Color32::from_rgb(174, 193, 218);
    let warn_col = egui::Color32::from_rgb(245, 196, 81);
    let border_col = if active.is_some() {
        egui::Color32::from_rgb(56, 76, 104)
    } else {
        egui::Color32::from_rgb(180, 120, 40)
    };

    egui::Area::new(egui::Id::unique("web_model_corner_notice"))
        .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -32.0])
        .order(egui::Order::Foreground)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(card_fill)
                .stroke(egui::Stroke::new(1.0, border_col))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(14, 10))
                .shadow(egui::Shadow {
                    offset: [0, 4],
                    blur: 14,
                    spread: 1,
                    color: egui::Color32::from_black_alpha(100),
                })
                .show(ui, |ui| {
                    ui.set_width(inner_w);
                    if let Some((key, step_label, loaded, total)) = active {
                        let frac = total.and_then(|t| {
                            let eff = t.max(loaded);
                            (eff > 0).then(|| (loaded as f32 / eff as f32).clamp(0.0, 1.0))
                        });
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(14.0));
                            ui.label(
                                egui::RichText::new(key.display_label())
                                    .strong()
                                    .size(12.0)
                                    .color(title_col),
                            );
                        });
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{step_label} — {}",
                                WebModelManager::format_download_detail(loaded, total)
                            ))
                            .size(11.0)
                            .color(detail_col),
                        );
                        if let Some(f) = frac {
                            ui.add_space(4.0);
                            ui.add(
                                egui::ProgressBar::new(f)
                                    .desired_width(inner_w)
                                    .show_percentage(),
                            );
                        }
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Rule-based until loaded")
                                    .size(11.0)
                                    .color(warn_col),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button("Cancel")
                                        .on_hover_text("Cancel model download")
                                        .clicked()
                                    {
                                        mgr.cancel_download(key);
                                        ctx.request_repaint();
                                    }
                                },
                            );
                        });
                    } else if let Some((key, msg)) = failed.first() {
                        ui.label(egui::RichText::new(msg).strong().size(11.5).color(warn_col));
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui
                                .button(egui::RichText::new("Retry").size(11.5))
                                .on_hover_text("Retry downloading model weights")
                                .clicked()
                            {
                                mgr.retry_model(*key, ctx);
                                ctx.request_repaint();
                            }
                            if ui
                                .button(egui::RichText::new("Dismiss").size(11.5))
                                .on_hover_text("Keep rule-based predictions and hide this notice")
                                .clicked()
                            {
                                mgr.dismiss_failure(*key);
                                ctx.request_repaint();
                            }
                        });
                    }
                });
        });
}

/// Detect which supported heteronuclei appear in an iterator of element symbols.
pub fn detect_hetero_nuclei_in_symbols<'a>(
    symbols: impl Iterator<Item = &'a str>,
) -> Vec<HeteroNucleus> {
    let mut found = Vec::new();
    for sym in symbols {
        let nuc = match sym.trim() {
            "F" => Some(HeteroNucleus::F19),
            "P" => Some(HeteroNucleus::P31),
            "B" => Some(HeteroNucleus::B11),
            "Si" => Some(HeteroNucleus::Si29),
            _ => None,
        };
        if let Some(n) = nuc {
            if !found.contains(&n) {
                found.push(n);
            }
        }
    }
    found
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
fn is_key_already_registered(key: WebModelKey) -> bool {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::is_hetero_gnn_loaded;
    use nmr_core::chem_analyt::nmr_predict::{
        is_gnn_v2_loaded, is_hose_v2_loaded, is_train_scaffolds_v2_loaded,
    };
    match key {
        WebModelKey::SmallMoleculeSuite => {
            is_gnn_v2_loaded() && is_hose_v2_loaded() && is_train_scaffolds_v2_loaded()
        }
        WebModelKey::HeteroF19 => is_hetero_gnn_loaded(HeteroNucleus::F19),
        WebModelKey::HeteroP31 => is_hetero_gnn_loaded(HeteroNucleus::P31),
        WebModelKey::HeteroB11 => is_hetero_gnn_loaded(HeteroNucleus::B11),
        WebModelKey::HeteroSi29 => is_hetero_gnn_loaded(HeteroNucleus::Si29),
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn try_fetch_manifest(ctx: &egui::Context) -> BTreeMap<String, ModelManifestEntry> {
    let nonce = js_sys::Date::now() as u64;
    let url = format!("./models/manifest.json?t={nonce}");
    let dummy_cancel = AtomicBool::new(false);
    let Ok(bytes) = fetch_bytes_streaming(&url, None, ctx, &dummy_cancel, |_, _| {}).await else {
        return BTreeMap::new();
    };
    parse_model_manifest(&bytes).unwrap_or_default()
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn fetch_and_register_key(
    mgr: &WebModelManager,
    key: WebModelKey,
    ctx: &egui::Context,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        is_hetero_gnn_loaded, register_hetero_gnn_bytes,
    };
    use nmr_core::chem_analyt::nmr_predict::{
        is_gnn_v2_loaded, is_hose_v2_loaded, is_train_scaffolds_v2_loaded, register_gnn_v2_bytes,
        register_hose_v2_bytes, register_train_scaffolds_v2_bytes,
    };

    let manifest = try_fetch_manifest(ctx).await;

    match key {
        WebModelKey::SmallMoleculeSuite => {
            let items: &[(&str, &str)] = &[
                ("nmr_gnn_v2.bin", "1H/13C GNN v2"),
                ("nmr_hose_v2.onmr", "1H/13C HOSE v2"),
                ("nmr_train_scaffolds_v2.bin", "Train Scaffolds v2"),
            ];
            let sizes: Vec<u64> = items
                .iter()
                .map(|&(name, _)| {
                    manifest
                        .get(name)
                        .map(|e| e.bytes)
                        .filter(|&b| b > 0)
                        .or_else(|| known_model_uncompressed_bytes(name))
                        .unwrap_or(0)
                })
                .collect();
            let expected_total: u64 = sizes.iter().sum();
            let mut completed_bytes: u64 = 0;

            for (idx, &(filename, step_label)) in items.iter().enumerate() {
                if cancel_flag.load(Ordering::Relaxed) {
                    return Err("Download cancelled".to_string());
                }
                let approx_size = sizes[idx];
                let already = match filename {
                    "nmr_gnn_v2.bin" => is_gnn_v2_loaded(),
                    "nmr_hose_v2.onmr" => is_hose_v2_loaded(),
                    "nmr_train_scaffolds_v2.bin" => is_train_scaffolds_v2_loaded(),
                    _ => false,
                };
                if already {
                    completed_bytes = completed_bytes.saturating_add(approx_size);
                    continue;
                }
                let entry = manifest.get(filename);
                let url = model_fetch_url(filename, entry);
                let base_loaded = completed_bytes;
                let bytes = fetch_bytes_streaming(
                    &url,
                    Some(approx_size),
                    ctx,
                    cancel_flag,
                    |loaded, _total| {
                        if let Ok(mut map) = mgr.states.lock() {
                            map.insert(
                                key,
                                WebModelLoadState::Downloading {
                                    label: format!("Fetching {step_label}"),
                                    loaded_bytes: base_loaded.saturating_add(loaded),
                                    total_bytes: Some(expected_total.max(base_loaded + loaded)),
                                },
                            );
                        }
                    },
                )
                .await?;
                verify_manifest_sha256(filename, &bytes, entry)?;
                completed_bytes = completed_bytes.saturating_add(bytes.len() as u64);
                match filename {
                    "nmr_gnn_v2.bin" => {
                        register_gnn_v2_bytes(&bytes).map_err(|e| e.to_string())?;
                    }
                    "nmr_hose_v2.onmr" => {
                        register_hose_v2_bytes(&bytes)?;
                    }
                    "nmr_train_scaffolds_v2.bin" => {
                        register_train_scaffolds_v2_bytes(&bytes)?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        WebModelKey::HeteroF19
        | WebModelKey::HeteroP31
        | WebModelKey::HeteroB11
        | WebModelKey::HeteroSi29 => {
            let (nucleus, filename) = match key {
                WebModelKey::HeteroF19 => (HeteroNucleus::F19, "nmr_gnn_19f_v1.bin"),
                WebModelKey::HeteroP31 => (HeteroNucleus::P31, "nmr_gnn_31p_v1.bin"),
                WebModelKey::HeteroB11 => (HeteroNucleus::B11, "nmr_gnn_11b_v1.bin"),
                WebModelKey::HeteroSi29 => (HeteroNucleus::Si29, "nmr_gnn_29si_v1.bin"),
                WebModelKey::SmallMoleculeSuite => unreachable!(),
            };
            if is_hetero_gnn_loaded(nucleus) {
                return Ok(());
            }
            let entry = manifest.get(filename);
            let known_bytes = entry
                .map(|e| e.bytes)
                .filter(|&b| b > 0)
                .or_else(|| known_model_uncompressed_bytes(filename));
            let url = model_fetch_url(filename, entry);
            let bytes =
                fetch_bytes_streaming(&url, known_bytes, ctx, cancel_flag, |loaded, total| {
                    if let Ok(mut map) = mgr.states.lock() {
                        map.insert(
                            key,
                            WebModelLoadState::Downloading {
                                label: key.display_label().to_string(),
                                loaded_bytes: loaded,
                                total_bytes: total.map(|t| t.max(loaded)),
                            },
                        );
                    }
                })
                .await?;
            verify_manifest_sha256(filename, &bytes, entry)?;
            register_hetero_gnn_bytes(nucleus, &bytes).map_err(|e| e.to_string())
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn fetch_bytes_streaming<F>(
    url: &str,
    known_uncompressed_bytes: Option<u64>,
    ctx: &egui::Context,
    cancel_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<Vec<u8>, String>
where
    F: FnMut(u64, Option<u64>),
{
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen_futures::JsFuture;

    if cancel_flag.load(Ordering::Relaxed) {
        return Err("Download cancelled".to_string());
    }
    let window = web_sys::window().ok_or_else(|| "Browser window unavailable".to_string())?;
    let resp_val = JsFuture::from(window.fetch_with_str(url))
        .await
        .map_err(|e| format!("fetch failed for {url}: {e:?}"))?;
    let resp: web_sys::Response = resp_val
        .dyn_into()
        .map_err(|_| format!("invalid Response object for {url}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} fetching {url}", resp.status()));
    }

    // Never trust Content-Length on Content-Encoding: gzip/br responses because
    // ReadableStream yields decompressed bytes.
    let encoded = resp
        .headers()
        .get("content-encoding")
        .ok()
        .flatten()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let header_bytes = if encoded {
        None
    } else {
        resp.headers()
            .get("content-length")
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
    };
    let total_bytes = known_uncompressed_bytes.filter(|&n| n > 0).or(header_bytes);
    on_progress(0, total_bytes);
    ctx.request_repaint();

    if let Some(body) = resp.body() {
        if let Ok(reader) = body
            .get_reader()
            .dyn_into::<web_sys::ReadableStreamDefaultReader>()
        {
            let mut out = if let Some(cap) = total_bytes.and_then(|n| usize::try_from(n).ok()) {
                Vec::with_capacity(cap.min(16 * 1024 * 1024))
            } else {
                Vec::new()
            };
            let mut last_repainted_bytes: u64 = 0;
            loop {
                if cancel_flag.load(Ordering::Relaxed) {
                    let _ = reader.cancel();
                    return Err("Download cancelled".to_string());
                }
                let step = JsFuture::from(reader.read())
                    .await
                    .map_err(|e| format!("stream read failed for {url}: {e:?}"))?;
                let done = js_sys::Reflect::get(&step, &"done".into())
                    .ok()
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                if done {
                    break;
                }
                if let Ok(val) = js_sys::Reflect::get(&step, &"value".into()) {
                    if !val.is_undefined() && !val.is_null() {
                        let chunk = js_sys::Uint8Array::new(&val);
                        let len = chunk.length() as usize;
                        let start = out.len();
                        out.resize(start + len, 0);
                        chunk.copy_to(&mut out[start..]);
                        let loaded = out.len() as u64;
                        on_progress(loaded, total_bytes);
                        if loaded.saturating_sub(last_repainted_bytes) >= 64 * 1024 {
                            last_repainted_bytes = loaded;
                            ctx.request_repaint();
                        }
                    }
                }
            }
            on_progress(out.len() as u64, total_bytes.or(Some(out.len() as u64)));
            ctx.request_repaint();
            return Ok(out);
        }
    }

    // Fallback when ReadableStream is unavailable.
    let buf_promise = resp
        .array_buffer()
        .map_err(|e| format!("array_buffer failed for {url}: {e:?}"))?;
    let buf = JsFuture::from(buf_promise)
        .await
        .map_err(|e| format!("array_buffer await failed for {url}: {e:?}"))?;
    if cancel_flag.load(Ordering::Relaxed) {
        return Err("Download cancelled".to_string());
    }
    let arr = js_sys::Uint8Array::new(&buf);
    let out = arr.to_vec();
    on_progress(out.len() as u64, Some(out.len() as u64));
    ctx.request_repaint();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_text_rect(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Rect> {
        fn walk(shape: &egui::Shape, needle: &str) -> Option<egui::Rect> {
            match shape {
                egui::Shape::Text(ts) if ts.galley.text().contains(needle) => {
                    Some(ts.galley.rect.translate(ts.pos.to_vec2()))
                }
                egui::Shape::Vec(v) => v.iter().find_map(|s| walk(s, needle)),
                _ => None,
            }
        }
        shapes.iter().find_map(|cs| walk(&cs.shape, needle))
    }

    #[test]
    fn test_centered_loading_overlay_geometry() {
        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        let mut resp = LoadingOverlayResponse::default();
        let mut out = egui::FullOutput::default();
        // Run two frames so `egui::Area::anchor(CENTER_CENTER)` settles on measured card size.
        for _ in 0..2 {
            let raw = egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            };
            out = ctx.run_ui(raw, |ui| {
                resp = render_centered_loading_overlay(
                    ui.ctx(),
                    "test_centered_overlay",
                    "Loading Ubiquitin",
                    "file 2/5 — HNCACB (4.2 MB)",
                    Some("Cloud drive detected"),
                    Some(0.4),
                    Some("Cancel"),
                    true,
                );
            });
        }
        assert!(!resp.cancelled);

        let rect = find_text_rect(&out.shapes, "Loading Ubiquitin")
            .expect("overlay title text must be rendered");
        let vp_center = viewport.center();
        assert!(
            (rect.center().x - vp_center.x).abs() < 4.0,
            "overlay title X center ({:.1}) must match viewport X center ({:.1})",
            rect.center().x,
            vp_center.x
        );
        assert!(
            (rect.center().y - vp_center.y).abs() < 80.0,
            "overlay title Y center ({:.1}) must sit near viewport Y center ({:.1})",
            rect.center().y,
            vp_center.y
        );
    }

    #[test]
    fn test_web_model_helpers() {
        assert_eq!(
            WebModelManager::format_download_detail(2 * 1024 * 1024, Some(4 * 1024 * 1024)),
            "2.0 / 4.0 MB"
        );
        // Compressed Content-Length edge case: total < loaded must never display "17.1 / 6.8 MB".
        assert_eq!(
            WebModelManager::format_download_detail(10 * 1024 * 1024, Some(4 * 1024 * 1024)),
            "10.0 / 10.0 MB"
        );
        assert_eq!(
            WebModelManager::format_download_detail(512 * 1024, None),
            "0.5 MB"
        );
        assert_eq!(
            known_model_uncompressed_bytes("nmr_gnn_19f_v1.bin"),
            Some(1_637_213)
        );
        let syms = ["C", "H", "F", "P", "F", "Si", "O"];
        let found = detect_hetero_nuclei_in_symbols(syms.into_iter());
        assert_eq!(
            found,
            vec![HeteroNucleus::F19, HeteroNucleus::P31, HeteroNucleus::Si29]
        );
    }

    #[test]
    fn test_manifest_parsing_versioned_url_and_sha_check() {
        let payload = b"hello ferric model";
        let sha = nmr_core::torsion_db::sha256_hex(payload);
        let json = format!(
            r#"{{"schema":"ferric-web-models-v1","models":[{{"filename":"nmr_gnn_v2.bin","bytes":{},"sha256":"{}"}}]}}"#,
            payload.len(),
            sha
        );
        let manifest = parse_model_manifest(json.as_bytes()).expect("parse manifest");
        let entry = manifest.get("nmr_gnn_v2.bin").expect("entry present");
        let url = model_fetch_url("nmr_gnn_v2.bin", Some(entry));
        assert_eq!(url, format!("./models/nmr_gnn_v2.bin?v={}", &sha[..8]));
        assert!(verify_manifest_sha256("nmr_gnn_v2.bin", payload, Some(entry)).is_ok());
        assert!(
            verify_manifest_sha256("nmr_gnn_v2.bin", b"older cached bytes", Some(entry)).is_err()
        );
    }

    #[test]
    fn test_short_failure_summary_retry_cancel_and_corner_notice() {
        let long_sha_err = "Checksum mismatch expected=a7907981e6b31c1ee4391217b4162311d43a65b50bf4f8ea9437c7f9f18c4d80 actual=0000000000000000";
        let summary = short_failure_summary(WebModelKey::SmallMoleculeSuite, long_sha_err);
        assert_eq!(summary, "Model download failed — showing rule-based shifts");
        assert!(!summary.contains("a7907981"));

        let mgr = WebModelManager::new();
        let ctx = egui::Context::default();
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(
                WebModelKey::SmallMoleculeSuite,
                WebModelLoadState::Downloading {
                    label: "Fetching 1H/13C GNN v2".to_string(),
                    loaded_bytes: 2 * 1024 * 1024,
                    total_bytes: Some(7_492_406),
                },
            );
        }
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut flags) = mgr.cancel_flags.lock() {
            flags.insert(WebModelKey::SmallMoleculeSuite, Arc::clone(&flag));
        }
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        let mut out_dl = egui::FullOutput::default();
        for _ in 0..2 {
            out_dl = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| render_web_model_corner_notice(ui.ctx(), &mgr),
            );
        }
        assert!(find_text_rect(&out_dl.shapes, "Cancel").is_some());
        mgr.cancel_download(WebModelKey::SmallMoleculeSuite);
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(mgr.failed_models().len(), 1);

        // Corner notice shows Retry + Dismiss on failure.
        let mut out_fail = egui::FullOutput::default();
        for _ in 0..2 {
            out_fail = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| render_web_model_corner_notice(ui.ctx(), &mgr),
            );
        }
        assert!(find_text_rect(&out_fail.shapes, "Retry").is_some());
        assert!(find_text_rect(&out_fail.shapes, "Dismiss").is_some());

        // retry_model clears Failed state so download can proceed again.
        mgr.retry_model(WebModelKey::SmallMoleculeSuite, &ctx);
        assert!(mgr.failed_models().is_empty());

        // dismiss_failure hides persistent notice without retrying.
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(
                WebModelKey::HeteroF19,
                WebModelLoadState::Failed(short_failure_summary(WebModelKey::HeteroF19, "net")),
            );
        }
        assert_eq!(mgr.failed_models().len(), 1);
        mgr.dismiss_failure(WebModelKey::HeteroF19);
        assert!(mgr.failed_models().is_empty());
    }
}
