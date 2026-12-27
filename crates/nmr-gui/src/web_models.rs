//! Lazy on-demand ML/HOSE model loader for `wasm32` builds without `embedded-models`,
//! plus shared centered loading overlay and non-blocking model-download notice helpers.
//!
//! Provenance: Original clean-room Rust module using the standard browser Fetch API
//! (`AbortController`, `ReadableStream` streaming with `arrayBuffer` fallback),
//! `manifest.json` SHA-256 verification / cache-busting, attempt-numbered task ownership,
//! atomic 3-file registration, and `egui::Area` layouts. On native desktop/CLI and
//! default `embedded-models` builds, all model-ensure calls are instant no-ops with
//! zero network traffic.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
use std::sync::atomic::AtomicU64;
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
    ("nmr_familiarity_v1.bin", 201_562),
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
    /// Per-atom chemistry familiarity table (`nmr_familiarity_v1.bin`).
    Familiarity,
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
            Self::Familiarity => "Chemistry Familiarity Table",
            Self::HeteroF19 => "19F NMRexp GNN Model",
            Self::HeteroP31 => "31P NMRexp GNN Model",
            Self::HeteroB11 => "11B NMRexp GNN Model",
            Self::HeteroSi29 => "29Si NMRexp GNN Model",
        }
    }

    pub const fn short_nucleus_label(self) -> &'static str {
        match self {
            Self::SmallMoleculeSuite => "Model",
            Self::Familiarity => "Familiarity",
            Self::HeteroF19 => "19F model",
            Self::HeteroP31 => "31P model",
            Self::HeteroB11 => "11B model",
            Self::HeteroSi29 => "29Si model",
        }
    }
}

/// Concise, user-readable failure message (never embeds raw 64-character SHA digests).
pub fn short_failure_summary(key: WebModelKey, err: &str) -> String {
    let cancelled = err.to_ascii_lowercase().contains("cancelled");
    if key == WebModelKey::Familiarity {
        return if cancelled {
            "Familiarity check download cancelled — unfamiliar-chemistry check unavailable"
                .to_string()
        } else {
            "Familiarity check download failed — unfamiliar-chemistry check unavailable".to_string()
        };
    }
    let prefix = key.short_nucleus_label();
    if cancelled {
        format!("{prefix} download cancelled — showing rule-based shifts")
    } else {
        format!("{prefix} download failed — showing rule-based shifts")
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
    /// User explicitly dismissed a failed/cancelled notice; `ensure_*` must NOT auto-restart.
    /// Only explicit Retry (or clicking the `"Rule-based (approx.)"` badge) exits this state.
    Dismissed,
}

/// Completion notification emitted when a background web model download finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebModelCompletionEvent {
    pub key: WebModelKey,
    pub ok: bool,
    pub detail: Option<String>,
}

/// Tracks one active attempt so stale cancelled tasks can never clobber a newer Retry attempt.
struct AttemptHandle {
    attempt_id: u64,
    cancel_flag: Arc<AtomicBool>,
    #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
    abort_controller: Option<web_sys::AbortController>,
}

/// Returns `true` when compiled for `wasm32` without `embedded-models`.
pub const fn is_lazy_web_build() -> bool {
    cfg!(all(
        target_arch = "wasm32",
        not(feature = "embedded-models")
    ))
}

/// View-scoped context controlling which dismissed heteronucleus Retry chips should be visible.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WebModelNoticeContext {
    /// `true` only when the user is viewing a Small Molecule / 1D Studio workspace.
    pub is_small_molecule_view: bool,
    /// Heteronuclei present in the currently active small molecule (sketcher / elucidation / 1D).
    pub active_hetero_nuclei: Vec<HeteroNucleus>,
}

/// Thread-safe / wasm-safe manager coordinating lazy model fetches, attempt-safe cancellation,
/// explicit retries, persistent dismissal, and non-blocking UI progress notices.
#[derive(Clone, Default)]
pub struct WebModelManager {
    states: Arc<Mutex<BTreeMap<WebModelKey, WebModelLoadState>>>,
    hidden_dismissed_chips: Arc<Mutex<BTreeSet<WebModelKey>>>,
    dismissed_recently: Arc<AtomicBool>,
    completions: Arc<Mutex<Vec<WebModelCompletionEvent>>>,
    active_attempts: Arc<Mutex<BTreeMap<WebModelKey, AttemptHandle>>>,
    #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
    next_attempt_id: Arc<AtomicU64>,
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

    /// Returns `true` if `key` currently has an active in-flight download.
    pub fn is_downloading(&self, key: WebModelKey) -> bool {
        self.states
            .lock()
            .ok()
            .and_then(|m| {
                matches!(m.get(&key), Some(WebModelLoadState::Downloading { .. })).then_some(true)
            })
            .unwrap_or(false)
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

    /// Returns dismissed heteronucleus models whose Retry chip has not been explicitly closed,
    /// so the UI can keep a tiny non-intrusive Retry chip available without reloading the page.
    pub fn dismissed_hetero_models(&self) -> Vec<WebModelKey> {
        let Ok(map) = self.states.lock() else {
            return Vec::new();
        };
        let hidden = self.hidden_dismissed_chips.lock().ok();
        map.iter()
            .filter_map(|(&key, st)| match (key, st) {
                (WebModelKey::SmallMoleculeSuite | WebModelKey::Familiarity, _) => None,
                (_, WebModelLoadState::Dismissed) => {
                    if hidden.as_ref().is_some_and(|h| h.contains(&key)) {
                        None
                    } else {
                        Some(key)
                    }
                }
                _ => None,
            })
            .collect()
    }

    /// Returns dismissed heteronucleus models filtered by view scope and active molecule nuclei.
    pub fn visible_dismissed_hetero_models(
        &self,
        notice_ctx: &WebModelNoticeContext,
    ) -> Vec<WebModelKey> {
        if !notice_ctx.is_small_molecule_view {
            return Vec::new();
        }
        self.dismissed_hetero_models()
            .into_iter()
            .filter(|k| {
                notice_ctx
                    .active_hetero_nuclei
                    .iter()
                    .any(|&n| WebModelKey::from_hetero(n) == *k)
            })
            .collect()
    }

    /// Hide a dismissed heteronucleus Retry chip (via `×`) without clearing its `Dismissed`
    /// state, so `ensure_hetero_model` still never auto-restarts until the user explicitly retries.
    pub fn close_dismissed_notice(&self, key: WebModelKey) {
        if let Ok(mut hidden) = self.hidden_dismissed_chips.lock() {
            hidden.insert(key);
        }
    }

    /// Returns `true` when the user closed a dismissed notice chip via `×`.
    pub fn is_dismissed_notice_closed(&self, key: WebModelKey) -> bool {
        self.hidden_dismissed_chips
            .lock()
            .ok()
            .is_some_and(|h| h.contains(&key))
    }

    /// Cancel an active model download cleanly (and abort any in-flight browser fetch via
    /// `AbortController` immediately).
    pub fn cancel_download(&self, key: WebModelKey) {
        if let Ok(mut attempts) = self.active_attempts.lock() {
            if let Some(handle) = attempts.remove(&key) {
                handle.cancel_flag.store(true, Ordering::Relaxed);
                #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
                if let Some(ctrl) = handle.abort_controller {
                    ctrl.abort();
                }
            }
        }
        if let Ok(mut map) = self.states.lock() {
            if matches!(map.get(&key), Some(WebModelLoadState::Downloading { .. })) {
                map.insert(
                    key,
                    WebModelLoadState::Failed(short_failure_summary(key, "Download cancelled")),
                );
            }
        }
    }

    /// Fast-path check: returns `true` only if at least one non-closed dismissed heteronucleus
    /// notice exists. Allows hosts to skip SMILES parsing on every frame when false.
    pub fn has_any_dismissed_hetero(&self) -> bool {
        let Ok(map) = self.states.lock() else {
            return false;
        };
        let hidden = self.hidden_dismissed_chips.lock().ok();
        map.iter().any(|(&key, st)| {
            !matches!(
                key,
                WebModelKey::SmallMoleculeSuite | WebModelKey::Familiarity
            ) && matches!(st, WebModelLoadState::Dismissed)
                && !hidden.as_ref().is_some_and(|h| h.contains(&key))
        })
    }

    /// Returns `true` and resets the flag if a failure notice was dismissed since the last check.
    pub fn take_dismissed_flag(&self) -> bool {
        self.dismissed_recently.swap(false, Ordering::Relaxed)
    }

    /// Dismiss a failed/cancelled notice permanently for this session until the user explicitly
    /// clicks Retry or the `"Rule-based (approx.)"` badge.
    pub fn dismiss_failure(&self, key: WebModelKey) {
        if let Ok(mut map) = self.states.lock() {
            if matches!(map.get(&key), Some(WebModelLoadState::Failed(_))) {
                map.insert(key, WebModelLoadState::Dismissed);
                if let Ok(mut hidden) = self.hidden_dismissed_chips.lock() {
                    hidden.remove(&key);
                }
                self.dismissed_recently.store(true, Ordering::Relaxed);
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

    /// Inject a load state directly (used by layout-shift tests verifying 0 px geometry across
    /// Idle -> Downloading -> Failed -> Dismissed -> Closed transitions).
    #[doc(hidden)]
    pub fn inject_test_state_for_layout(&self, key: WebModelKey, state: WebModelLoadState) {
        if let Ok(mut map) = self.states.lock() {
            map.insert(key, state);
        }
    }

    /// Finalize an attempt ONLY if `attempt_id` is still the current active attempt for `key`.
    /// Returns `true` if this attempt owned the state and applied the update.
    pub fn finish_attempt(
        &self,
        key: WebModelKey,
        attempt_id: u64,
        result: Result<(), String>,
    ) -> bool {
        let still_current = if let Ok(mut attempts) = self.active_attempts.lock() {
            if attempts.get(&key).map(|h| h.attempt_id) == Some(attempt_id) {
                attempts.remove(&key);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !still_current {
            return false;
        }
        match result {
            Ok(()) => {
                if let Ok(mut map) = self.states.lock() {
                    map.insert(key, WebModelLoadState::Ready);
                }
                if let Ok(mut q) = self.completions.lock() {
                    q.push(WebModelCompletionEvent {
                        key,
                        ok: true,
                        detail: None,
                    });
                }
            }
            Err(msg) => {
                let short = short_failure_summary(key, &msg);
                if let Ok(mut map) = self.states.lock() {
                    map.insert(key, WebModelLoadState::Failed(short.clone()));
                }
                if let Ok(mut q) = self.completions.lock() {
                    q.push(WebModelCompletionEvent {
                        key,
                        ok: false,
                        detail: Some(short),
                    });
                }
            }
        }
        true
    }

    /// Update download progress ONLY if `attempt_id` is still current.
    #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
    fn update_progress_if_current(
        &self,
        key: WebModelKey,
        attempt_id: u64,
        label: String,
        loaded_bytes: u64,
        total_bytes: Option<u64>,
    ) {
        let is_current = self
            .active_attempts
            .lock()
            .ok()
            .and_then(|a| a.get(&key).map(|h| h.attempt_id))
            == Some(attempt_id);
        if !is_current {
            return;
        }
        if let Ok(mut map) = self.states.lock() {
            map.insert(
                key,
                WebModelLoadState::Downloading {
                    label,
                    loaded_bytes,
                    total_bytes,
                },
            );
        }
    }

    /// Ensure the 1H/13C GNN + HOSE + training scaffold models are loaded (no-op unless
    /// compiled for `wasm32` without `embedded-models`; respects `Dismissed` & `Failed`).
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

    /// Ensure the per-atom chemistry familiarity table (`nmr_familiarity_v1.bin`) is loaded
    /// (no-op unless compiled for `wasm32` without `embedded-models`; respects `Dismissed` &
    /// `Failed`). Gracefully leaves `embedded_familiarity_table()` returning `None` until ready.
    pub fn ensure_familiarity_model(&self, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            self.start_if_idle(WebModelKey::Familiarity, ctx);
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = ctx;
        }
    }

    /// Ensure the `NMRexp` GNN bundle for a specific heteronucleus is loaded (no-op unless
    /// compiled for `wasm32` without `embedded-models`; respects `Dismissed` & `Failed`).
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

    /// Explicitly retry downloading a previously failed, cancelled, or dismissed model group.
    pub fn retry_model(&self, key: WebModelKey, ctx: &egui::Context) {
        if let Ok(mut hidden) = self.hidden_dismissed_chips.lock() {
            hidden.remove(&key);
        }
        if let Ok(mut map) = self.states.lock() {
            if matches!(
                map.get(&key),
                Some(WebModelLoadState::Failed(_)) | Some(WebModelLoadState::Dismissed)
            ) {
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
        {
            let Ok(mut map) = self.states.lock() else {
                return;
            };
            match map.get(&key) {
                Some(WebModelLoadState::Downloading { .. })
                | Some(WebModelLoadState::Ready)
                | Some(WebModelLoadState::Failed(_))
                | Some(WebModelLoadState::Dismissed) => return,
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
        let attempt_id = self.next_attempt_id.fetch_add(1, Ordering::Relaxed) + 1;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let abort_controller = web_sys::AbortController::new().ok();
        let abort_signal = abort_controller.as_ref().map(|c| c.signal());
        if let Ok(mut attempts) = self.active_attempts.lock() {
            attempts.insert(
                key,
                AttemptHandle {
                    attempt_id,
                    cancel_flag: Arc::clone(&cancel_flag),
                    abort_controller,
                },
            );
        }
        let mgr = self.clone();
        let egui_ctx = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = fetch_and_register_key(
                &mgr,
                key,
                attempt_id,
                &egui_ctx,
                &cancel_flag,
                abort_signal.as_ref(),
            )
            .await;
            if mgr.finish_attempt(key, attempt_id, result) {
                egui_ctx.request_repaint();
            }
        });
    }
}

fn notice_dismissed_keys(
    mgr: &WebModelManager,
    notice_ctx: Option<&WebModelNoticeContext>,
) -> Vec<WebModelKey> {
    match notice_ctx {
        Some(ctx) => mgr.visible_dismissed_hetero_models(ctx),
        None => mgr.dismissed_hetero_models(),
    }
}

/// Returns `true` if there is any active, failed, or view-scoped dismissed model notice to show.
pub fn has_visible_web_model_notice(
    mgr: &WebModelManager,
    notice_ctx: &WebModelNoticeContext,
) -> bool {
    mgr.active_download().is_some()
        || !mgr.failed_models().is_empty()
        || !mgr.visible_dismissed_hetero_models(notice_ctx).is_empty()
}

/// Minimum inline horizontal width (in logical pixels) needed to render the current web-model
/// notice inside the fixed-height Desktop/Tablet status bar without clipping or overlapping.
pub fn required_inline_notice_width(
    mgr: &WebModelManager,
    notice_ctx: &WebModelNoticeContext,
) -> f32 {
    if mgr.active_download().is_some() || !mgr.failed_models().is_empty() {
        360.0
    } else {
        let n = mgr.visible_dismissed_hetero_models(notice_ctx).len();
        if n == 0 {
            0.0
        } else {
            200.0 * (n.min(2) as f32)
        }
    }
}

/// Returns `true` if `msg` matches a generated web-model download failure/cancellation summary.
pub fn is_web_model_failure_status(msg: &str) -> bool {
    let trimmed = msg.trim();
    if trimmed.is_empty() {
        return false;
    }
    const ALL_KEYS: [WebModelKey; 6] = [
        WebModelKey::SmallMoleculeSuite,
        WebModelKey::Familiarity,
        WebModelKey::HeteroF19,
        WebModelKey::HeteroP31,
        WebModelKey::HeteroB11,
        WebModelKey::HeteroSi29,
    ];
    ALL_KEYS.iter().any(|&k| {
        trimmed == short_failure_summary(k, "failed")
            || trimmed == short_failure_summary(k, "cancelled")
    })
}

/// Render a compact single-line model notice inline inside the fixed-height Desktop/Tablet bottom
/// status bar (`draw_bottom_status_bar`), guaranteeing `0.0 px` viewport / central-panel layout
/// shift across Idle -> Downloading -> Failed -> Dismissed -> Closed transitions.
/// Returns `true` if anything was rendered.
pub fn render_web_model_status_bar_inline(
    ui: &mut egui::Ui,
    mgr: &WebModelManager,
    notice_ctx: &WebModelNoticeContext,
) -> bool {
    let active = mgr.active_download();
    let failed = mgr.failed_models();
    let dismissed_hetero = mgr.visible_dismissed_hetero_models(notice_ctx);
    if active.is_none() && failed.is_empty() && dismissed_hetero.is_empty() {
        return false;
    }

    let ctx = ui.ctx().clone();
    let title_col = egui::Color32::from_rgb(240, 246, 255);
    let detail_col = egui::Color32::from_rgb(174, 193, 218);
    let warn_col = egui::Color32::from_rgb(245, 196, 81);
    let prev_spacing = ui.spacing().item_spacing;
    ui.spacing_mut().item_spacing = egui::vec2(5.0, 0.0);

    let compact_btn = |ui: &mut egui::Ui, label: &str, hover: &str| -> bool {
        ui.add(
            egui::Button::new(egui::RichText::new(label).size(10.5))
                .corner_radius(egui::CornerRadius::same(3))
                .min_size(egui::vec2(0.0, 16.0)),
        )
        .on_hover_text(hover)
        .clicked()
    };

    if let Some((key, _step_label, loaded, total)) = active {
        let frac = total.and_then(|t| {
            let eff = t.max(loaded);
            (eff > 0).then(|| (loaded as f32 / eff as f32).clamp(0.0, 1.0))
        });
        ui.add(egui::Spinner::new().size(11.0));
        ui.label(
            egui::RichText::new(format!(
                "{} {}",
                key.short_nucleus_label(),
                WebModelManager::format_download_detail(loaded, total)
            ))
            .size(10.5)
            .color(title_col),
        );
        if let Some(f) = frac {
            ui.add(
                egui::ProgressBar::new(f)
                    .desired_width(64.0)
                    .desired_height(10.0)
                    .show_percentage(),
            );
        }
        if compact_btn(ui, "Cancel", "Cancel model download") {
            mgr.cancel_download(key);
            ctx.request_repaint();
        }
    } else if let Some((key, msg)) = failed.first() {
        ui.label(egui::RichText::new(msg).size(10.5).strong().color(warn_col));
        if compact_btn(ui, "Retry", "Retry downloading model weights") {
            mgr.retry_model(*key, &ctx);
            ctx.request_repaint();
        }
        if compact_btn(
            ui,
            "Dismiss",
            "Keep rule-based predictions and hide this notice",
        ) {
            mgr.dismiss_failure(*key);
            ctx.request_repaint();
        }
    } else {
        for key in dismissed_hetero {
            ui.label(
                egui::RichText::new(format!("{}: rule-based", key.short_nucleus_label()))
                    .size(10.5)
                    .color(detail_col),
            );
            if compact_btn(
                ui,
                &format!("Retry {}", key.short_nucleus_label()),
                "Retry downloading heteronucleus GNN weights",
            ) {
                mgr.retry_model(key, &ctx);
                ctx.request_repaint();
            }
            if compact_btn(ui, "×", "Close this notice for the session") {
                mgr.close_dismissed_notice(key);
                ctx.request_repaint();
            }
        }
    }

    ui.spacing_mut().item_spacing = prev_spacing;
    true
}

/// Render a non-layout-shifting floating bottom-left notice (`egui::Area`, `Order::Foreground`)
/// for CompactMobile and standalone callers. Anchored strictly above `bottom_nav_rect` (when
/// provided) so it produces `0.0 px` central-panel layout shift, never covers top-right
/// functional-group buttons (`C5..+CF3`), and never overlaps the mobile bottom navigation bar.
/// Returns `Some(area_rect)` when shown.
pub fn render_web_model_corner_notice(
    ui: &mut egui::Ui,
    mgr: &WebModelManager,
    bottom_nav_rect: Option<egui::Rect>,
) -> Option<egui::Rect> {
    render_web_model_corner_notice_with_context(ui, mgr, bottom_nav_rect, None)
}

/// View-scoped variant of [`render_web_model_corner_notice`]. When `notice_ctx` is `Some`,
/// dismissed heteronucleus chips are shown only in Small Molecule views where the active molecule
/// contains that heteronucleus.
pub fn render_web_model_corner_notice_with_context(
    ui: &mut egui::Ui,
    mgr: &WebModelManager,
    bottom_nav_rect: Option<egui::Rect>,
    notice_ctx: Option<&WebModelNoticeContext>,
) -> Option<egui::Rect> {
    let active = mgr.active_download();
    let failed = mgr.failed_models();
    let dismissed_hetero = notice_dismissed_keys(mgr, notice_ctx);
    if active.is_none() && failed.is_empty() && dismissed_hetero.is_empty() {
        return None;
    }

    let ctx = ui.ctx().clone();
    let screen_rect = ctx.content_rect();
    let max_card_w = (screen_rect.width() - 16.0).clamp(160.0, 460.0);
    let bottom_clearance = bottom_nav_rect
        .map(|nav| (screen_rect.bottom() - nav.top()).max(0.0) + 6.0)
        .unwrap_or(8.0);

    let card_fill = egui::Color32::from_rgba_unmultiplied(18, 25, 36, 238);
    let title_col = egui::Color32::from_rgb(240, 246, 255);
    let detail_col = egui::Color32::from_rgb(174, 193, 218);
    let warn_col = egui::Color32::from_rgb(245, 196, 81);
    let border_col = if active.is_some() {
        egui::Color32::from_rgb(56, 76, 104)
    } else if !failed.is_empty() {
        egui::Color32::from_rgb(180, 120, 40)
    } else {
        egui::Color32::from_rgb(45, 58, 78)
    };

    let resp = egui::Area::new(egui::Id::unique("web_model_corner_notice"))
        .order(egui::Order::Foreground)
        .interactable(true)
        .anchor(egui::Align2::LEFT_BOTTOM, [8.0, -bottom_clearance])
        .constrain(true)
        .show(&ctx, |ui| {
            egui::Frame::NONE
                .fill(card_fill)
                .stroke(egui::Stroke::new(1.0, border_col))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::symmetric(8, 5))
                .shadow(egui::Shadow {
                    offset: [0, 3],
                    blur: 10,
                    spread: 0,
                    color: egui::Color32::from_black_alpha(110),
                })
                .show(ui, |ui| {
                    ui.set_max_width((max_card_w - 16.0).max(140.0));
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                        if let Some((key, step_label, loaded, total)) = active {
                            let frac = total.and_then(|t| {
                                let eff = t.max(loaded);
                                (eff > 0).then(|| (loaded as f32 / eff as f32).clamp(0.0, 1.0))
                            });
                            ui.add(egui::Spinner::new().size(12.0));
                            ui.label(
                                egui::RichText::new(key.display_label())
                                    .strong()
                                    .size(11.0)
                                    .color(title_col),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "{step_label} — {}",
                                    WebModelManager::format_download_detail(loaded, total)
                                ))
                                .size(10.5)
                                .color(detail_col),
                            );
                            if let Some(f) = frac {
                                let bar_w = (max_card_w * 0.28).clamp(64.0, 120.0);
                                ui.add(
                                    egui::ProgressBar::new(f)
                                        .desired_width(bar_w)
                                        .show_percentage(),
                                );
                            }
                            ui.label(
                                egui::RichText::new("Rule-based until loaded")
                                    .size(10.5)
                                    .color(warn_col),
                            );
                            if ui
                                .small_button("Cancel")
                                .on_hover_text("Cancel model download")
                                .clicked()
                            {
                                mgr.cancel_download(key);
                                ctx.request_repaint();
                            }
                        } else if let Some((key, msg)) = failed.first() {
                            ui.label(egui::RichText::new(msg).strong().size(11.0).color(warn_col));
                            if ui
                                .small_button("Retry")
                                .on_hover_text("Retry downloading model weights")
                                .clicked()
                            {
                                mgr.retry_model(*key, &ctx);
                                ctx.request_repaint();
                            }
                            if ui
                                .small_button("Dismiss")
                                .on_hover_text("Keep rule-based predictions and hide this notice")
                                .clicked()
                            {
                                mgr.dismiss_failure(*key);
                                ctx.request_repaint();
                            }
                        } else {
                            for key in dismissed_hetero {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}: rule-based",
                                        key.short_nucleus_label()
                                    ))
                                    .size(10.5)
                                    .color(detail_col),
                                );
                                if ui
                                    .small_button(format!("Retry {}", key.short_nucleus_label()))
                                    .on_hover_text("Retry downloading heteronucleus GNN weights")
                                    .clicked()
                                {
                                    mgr.retry_model(key, &ctx);
                                    ctx.request_repaint();
                                }
                                if ui
                                    .small_button("×")
                                    .on_hover_text("Close this notice for the session")
                                    .clicked()
                                {
                                    mgr.close_dismissed_notice(key);
                                    ctx.request_repaint();
                                }
                            }
                        }
                    });
                });
        });

    Some(resp.response.rect)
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
    use nmr_core::chem_analyt::familiarity::is_familiarity_table_loaded;
    use nmr_core::chem_analyt::heteronuclei_nmrexp::is_hetero_gnn_loaded;
    use nmr_core::chem_analyt::nmr_predict::is_small_mol_ml_available;
    match key {
        WebModelKey::SmallMoleculeSuite => is_small_mol_ml_available(),
        WebModelKey::Familiarity => is_familiarity_table_loaded(),
        WebModelKey::HeteroF19 => is_hetero_gnn_loaded(HeteroNucleus::F19),
        WebModelKey::HeteroP31 => is_hetero_gnn_loaded(HeteroNucleus::P31),
        WebModelKey::HeteroB11 => is_hetero_gnn_loaded(HeteroNucleus::B11),
        WebModelKey::HeteroSi29 => is_hetero_gnn_loaded(HeteroNucleus::Si29),
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn try_fetch_manifest(
    ctx: &egui::Context,
    cancel_flag: &AtomicBool,
    abort_signal: Option<&web_sys::AbortSignal>,
) -> BTreeMap<String, ModelManifestEntry> {
    let nonce = js_sys::Date::now() as u64;
    let url = format!("./models/manifest.json?t={nonce}");
    let Ok(bytes) =
        fetch_bytes_streaming(&url, None, ctx, cancel_flag, abort_signal, |_, _| {}).await
    else {
        return BTreeMap::new();
    };
    parse_model_manifest(&bytes).unwrap_or_default()
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn fetch_and_register_key(
    mgr: &WebModelManager,
    key: WebModelKey,
    attempt_id: u64,
    ctx: &egui::Context,
    cancel_flag: &AtomicBool,
    abort_signal: Option<&web_sys::AbortSignal>,
) -> Result<(), String> {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        is_hetero_gnn_loaded, register_hetero_gnn_bytes,
    };
    use nmr_core::chem_analyt::nmr_predict::{
        register_gnn_v2_bytes, register_hose_v2_bytes, register_train_scaffolds_v2_bytes,
    };

    let manifest = try_fetch_manifest(ctx, cancel_flag, abort_signal).await;

    match key {
        WebModelKey::SmallMoleculeSuite => {
            // Download and SHA-verify ALL 3 files into temporary buffers first, then register
            // atomically together so a partial failure never leaves a GNN-only state.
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
            let mut gnn_buf: Option<Vec<u8>> = None;
            let mut hose_buf: Option<Vec<u8>> = None;
            let mut scaf_buf: Option<Vec<u8>> = None;

            for (idx, &(filename, step_label)) in items.iter().enumerate() {
                if cancel_flag.load(Ordering::Relaxed) {
                    return Err("Download cancelled".to_string());
                }
                let approx_size = sizes[idx];
                let entry = manifest.get(filename);
                let url = model_fetch_url(filename, entry);
                let base_loaded = completed_bytes;
                let bytes = fetch_bytes_streaming(
                    &url,
                    Some(approx_size),
                    ctx,
                    cancel_flag,
                    abort_signal,
                    |loaded, _total| {
                        mgr.update_progress_if_current(
                            key,
                            attempt_id,
                            format!("Fetching {step_label}"),
                            base_loaded.saturating_add(loaded),
                            Some(expected_total.max(base_loaded + loaded)),
                        );
                    },
                )
                .await?;
                verify_manifest_sha256(filename, &bytes, entry)?;
                completed_bytes = completed_bytes.saturating_add(bytes.len() as u64);
                match filename {
                    "nmr_gnn_v2.bin" => gnn_buf = Some(bytes),
                    "nmr_hose_v2.onmr" => hose_buf = Some(bytes),
                    "nmr_train_scaffolds_v2.bin" => scaf_buf = Some(bytes),
                    _ => {}
                }
            }
            if cancel_flag.load(Ordering::Relaxed) {
                return Err("Download cancelled".to_string());
            }
            let (Some(gnn), Some(hose), Some(scaf)) = (gnn_buf, hose_buf, scaf_buf) else {
                return Err("incomplete model bundle".to_string());
            };
            // Pre-validate all three before mutating any global OnceLock.
            nmr_core::chem_analyt::nmr_gnn::NmrGnnBundle::from_bytes(&gnn)
                .map_err(|e| e.to_string())?;
            nmr_core::chem_analyt::nmr_predict::OnmrTables::from_bytes(&hose)?;
            nmr_core::chem_analyt::nmr_gnn::TrainScaffoldTable::from_bytes(&scaf)?;
            register_gnn_v2_bytes(&gnn).map_err(|e| e.to_string())?;
            register_hose_v2_bytes(&hose)?;
            register_train_scaffolds_v2_bytes(&scaf)?;
            Ok(())
        }
        WebModelKey::Familiarity => {
            use nmr_core::chem_analyt::familiarity::{
                is_familiarity_table_loaded, register_familiarity_table_bytes,
            };
            if is_familiarity_table_loaded() {
                return Ok(());
            }
            let filename = "nmr_familiarity_v1.bin";
            let entry = manifest.get(filename);
            let known_bytes = entry
                .map(|e| e.bytes)
                .filter(|&b| b > 0)
                .or_else(|| known_model_uncompressed_bytes(filename));
            let url = model_fetch_url(filename, entry);
            let bytes = fetch_bytes_streaming(
                &url,
                known_bytes,
                ctx,
                cancel_flag,
                abort_signal,
                |loaded, total| {
                    mgr.update_progress_if_current(
                        key,
                        attempt_id,
                        key.display_label().to_string(),
                        loaded,
                        total.map(|t| t.max(loaded)),
                    );
                },
            )
            .await?;
            if cancel_flag.load(Ordering::Relaxed) {
                return Err("Download cancelled".to_string());
            }
            verify_manifest_sha256(filename, &bytes, entry)?;
            register_familiarity_table_bytes(&bytes)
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
                WebModelKey::SmallMoleculeSuite | WebModelKey::Familiarity => unreachable!(),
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
            let bytes = fetch_bytes_streaming(
                &url,
                known_bytes,
                ctx,
                cancel_flag,
                abort_signal,
                |loaded, total| {
                    mgr.update_progress_if_current(
                        key,
                        attempt_id,
                        key.display_label().to_string(),
                        loaded,
                        total.map(|t| t.max(loaded)),
                    );
                },
            )
            .await?;
            if cancel_flag.load(Ordering::Relaxed) {
                return Err("Download cancelled".to_string());
            }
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
    abort_signal: Option<&web_sys::AbortSignal>,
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
    let resp_val = if let Some(sig) = abort_signal {
        let init = web_sys::RequestInit::new();
        init.set_signal(Some(sig));
        JsFuture::from(window.fetch_with_str_and_init(url, &init)).await
    } else {
        JsFuture::from(window.fetch_with_str(url)).await
    }
    .map_err(|e| {
        if cancel_flag.load(Ordering::Relaxed) {
            "Download cancelled".to_string()
        } else {
            format!("fetch failed for {url}: {e:?}")
        }
    })?;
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
                let step = JsFuture::from(reader.read()).await.map_err(|e| {
                    if cancel_flag.load(Ordering::Relaxed) {
                        "Download cancelled".to_string()
                    } else {
                        format!("stream read failed for {url}: {e:?}")
                    }
                })?;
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
            out.textures_delta.clear();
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
        assert_eq!(
            known_model_uncompressed_bytes("nmr_familiarity_v1.bin"),
            Some(201_562)
        );
        assert_eq!(
            short_failure_summary(WebModelKey::Familiarity, "HTTP 404"),
            "Familiarity check download failed — unfamiliar-chemistry check unavailable"
        );
        assert!(is_web_model_failure_status(
            "Familiarity check download failed — unfamiliar-chemistry check unavailable"
        ));
        assert!(is_web_model_failure_status(
            "Familiarity check download cancelled — unfamiliar-chemistry check unavailable"
        ));
        let fam_mgr = WebModelManager::new();
        fam_mgr
            .inject_test_state_for_layout(WebModelKey::Familiarity, WebModelLoadState::Dismissed);
        assert!(!fam_mgr.has_any_dismissed_hetero());
        assert!(fam_mgr.dismissed_hetero_models().is_empty());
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
        let long_sha_err = "Checksum mismatch expected=a7907981e6b31c1ee4391217b4162311d43a65b50bf4f8ea9437c7f9f18c4d80";
        assert_eq!(
            short_failure_summary(WebModelKey::SmallMoleculeSuite, long_sha_err),
            "Model download failed — showing rule-based shifts"
        );
        assert_eq!(
            short_failure_summary(WebModelKey::HeteroF19, "HTTP 404"),
            "19F model download failed — showing rule-based shifts"
        );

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
        if let Ok(mut attempts) = mgr.active_attempts.lock() {
            attempts.insert(
                WebModelKey::SmallMoleculeSuite,
                AttemptHandle {
                    attempt_id: 1,
                    cancel_flag: Arc::clone(&flag),
                },
            );
        }
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        let mut out_dl = egui::FullOutput::default();
        for _ in 0..2 {
            out_dl = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    render_web_model_corner_notice(ui, &mgr, None);
                },
            );
            out_dl.textures_delta.clear();
        }
        assert!(find_text_rect(&out_dl.shapes, "Cancel").is_some());
        mgr.cancel_download(WebModelKey::SmallMoleculeSuite);
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(mgr.failed_models().len(), 1);

        let mut out_fail = egui::FullOutput::default();
        for _ in 0..2 {
            out_fail = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    render_web_model_corner_notice(ui, &mgr, None);
                },
            );
            out_fail.textures_delta.clear();
        }
        assert!(find_text_rect(&out_fail.shapes, "Retry").is_some());
        assert!(find_text_rect(&out_fail.shapes, "Dismiss").is_some());

        // Dismiss transitions to Dismissed (never Idle) so repeated ensure_* frames do NOT restart.
        mgr.dismiss_failure(WebModelKey::SmallMoleculeSuite);
        assert!(mgr.failed_models().is_empty());
        assert_eq!(
            mgr.states
                .lock()
                .ok()
                .and_then(|m| m.get(&WebModelKey::SmallMoleculeSuite).cloned()),
            Some(WebModelLoadState::Dismissed)
        );
        for _ in 0..5 {
            mgr.ensure_small_molecule_models(&ctx);
        }
        assert!(mgr.active_download().is_none());
        assert!(mgr.failed_models().is_empty());
        assert_eq!(
            mgr.states
                .lock()
                .ok()
                .and_then(|m| m.get(&WebModelKey::SmallMoleculeSuite).cloned()),
            Some(WebModelLoadState::Dismissed)
        );

        // Explicit Retry exits Dismissed back to Idle.
        mgr.retry_model(WebModelKey::SmallMoleculeSuite, &ctx);
        assert_eq!(
            mgr.states
                .lock()
                .ok()
                .and_then(|m| m.get(&WebModelKey::SmallMoleculeSuite).cloned()),
            Some(WebModelLoadState::Idle)
        );

        // M1: Dismissed heteronucleus model keeps a subtle Retry chip available.
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(WebModelKey::HeteroF19, WebModelLoadState::Dismissed);
        }
        assert_eq!(mgr.dismissed_hetero_models(), vec![WebModelKey::HeteroF19]);
        let mut out_het = egui::FullOutput::default();
        for _ in 0..2 {
            out_het = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    render_web_model_corner_notice(ui, &mgr, None);
                },
            );
            out_het.textures_delta.clear();
        }
        assert!(find_text_rect(&out_het.shapes, "Retry 19F model").is_some());
    }

    #[test]
    fn test_notice_strip_clears_toolbars_and_phone_nav() {
        // Desktop 1500x950: strip is docked strictly at bottom, disjoint from top-right toolbar.
        let mgr = WebModelManager::new();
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
        let ctx = egui::Context::default();
        let desktop_vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1500.0, 950.0));
        let top_right_fg_toolbar =
            egui::Rect::from_min_max(egui::pos2(900.0, 0.0), egui::pos2(1500.0, 140.0));
        let mut strip_rect = None;
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(desktop_vp),
                    ..Default::default()
                },
                |ui| {
                    strip_rect = render_web_model_corner_notice(ui, &mgr, None);
                },
            );
            out.textures_delta.clear();
        }
        let dr = strip_rect.expect("desktop strip rect must be returned");
        assert!(
            !dr.intersects(top_right_fg_toolbar),
            "notice strip ({dr:?}) must never overlap top-right toolbar ({top_right_fg_toolbar:?})"
        );
        assert!(
            dr.height() <= 60.0,
            "strip height ({:.1}) must stay compact",
            dr.height()
        );

        // Phone 412x900: floating bottom-left notice sits strictly above mobile_bottom_nav
        // and produces 0.0 px central-panel layout shift.
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(
                WebModelKey::SmallMoleculeSuite,
                WebModelLoadState::Failed(short_failure_summary(
                    WebModelKey::SmallMoleculeSuite,
                    "404",
                )),
            );
        }
        let phone_vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(412.0, 900.0));
        let mut phone_strip = None;
        let mut phone_nav = None;
        let mut central_with_notice = egui::Rect::ZERO;
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(phone_vp),
                    ..Default::default()
                },
                |ui| {
                    let nav = egui::Panel::bottom("test_mobile_bottom_nav")
                        .exact_size(44.0)
                        .show(ui, |ui| ui.label("1D / qNMR"));
                    phone_nav = Some(nav.response.rect);
                    let c = egui::CentralPanel::default().show(ui, |_ui| {});
                    central_with_notice = c.response.rect;
                    phone_strip = render_web_model_corner_notice(ui, &mgr, Some(nav.response.rect));
                },
            );
            out.textures_delta.clear();
        }
        let nr = phone_strip.expect("phone notice rect must be returned");
        let nav_r = phone_nav.expect("phone nav rect must be returned");
        assert!(
            nr.bottom() <= nav_r.top() + 0.01,
            "phone notice ({nr:?}) must sit above bottom nav ({nav_r:?})"
        );
        assert!(
            nr.right() <= phone_vp.right() + 0.01 && nr.left() >= phone_vp.left() - 0.01,
            "phone notice ({nr:?}) must stay clamped within viewport ({phone_vp:?})"
        );

        // Dismiss -> central panel height must change by EXACTLY 0.0 px.
        mgr.dismiss_failure(WebModelKey::SmallMoleculeSuite);
        let mut central_without_notice = egui::Rect::ZERO;
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(phone_vp),
                    ..Default::default()
                },
                |ui| {
                    let nav = egui::Panel::bottom("test_mobile_bottom_nav")
                        .exact_size(44.0)
                        .show(ui, |ui| ui.label("1D / qNMR"));
                    let c = egui::CentralPanel::default().show(ui, |_ui| {});
                    central_without_notice = c.response.rect;
                    let none = render_web_model_corner_notice(ui, &mgr, Some(nav.response.rect));
                    assert!(none.is_none());
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(
            central_with_notice.height(),
            central_without_notice.height(),
            "floating notice must produce exactly 0.0 px central-panel height shift"
        );
    }

    #[test]
    fn test_scoped_dismissed_hetero_notice_and_close_button() {
        let mgr = WebModelManager::new();
        let ctx = egui::Context::default();
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(WebModelKey::HeteroF19, WebModelLoadState::Dismissed);
        }

        // Hidden in Protein/Assign view even if molecule had F.
        let protein_ctx = WebModelNoticeContext {
            is_small_molecule_view: false,
            active_hetero_nuclei: vec![HeteroNucleus::F19],
        };
        assert!(mgr.visible_dismissed_hetero_models(&protein_ctx).is_empty());

        // Hidden in Small Molecule view when active molecule has NO F.
        let sm_no_f_ctx = WebModelNoticeContext {
            is_small_molecule_view: true,
            active_hetero_nuclei: vec![HeteroNucleus::P31],
        };
        assert!(mgr.visible_dismissed_hetero_models(&sm_no_f_ctx).is_empty());

        // Visible in Small Molecule view with fluorinated molecule.
        let sm_f_ctx = WebModelNoticeContext {
            is_small_molecule_view: true,
            active_hetero_nuclei: vec![HeteroNucleus::F19],
        };
        assert_eq!(
            mgr.visible_dismissed_hetero_models(&sm_f_ctx),
            vec![WebModelKey::HeteroF19]
        );

        let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        let mut out_vis = egui::FullOutput::default();
        for _ in 0..2 {
            out_vis = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(vp),
                    ..Default::default()
                },
                |ui| {
                    render_web_model_corner_notice_with_context(ui, &mgr, None, Some(&sm_f_ctx));
                },
            );
            out_vis.textures_delta.clear();
        }
        assert!(find_text_rect(&out_vis.shapes, "Retry 19F model").is_some());
        assert!(find_text_rect(&out_vis.shapes, "×").is_some());

        // Close via × hides the chip while keeping Dismissed state so ensure_* won't auto-restart.
        mgr.close_dismissed_notice(WebModelKey::HeteroF19);
        assert!(mgr.is_dismissed_notice_closed(WebModelKey::HeteroF19));
        assert!(mgr.visible_dismissed_hetero_models(&sm_f_ctx).is_empty());
        assert_eq!(
            mgr.states
                .lock()
                .ok()
                .and_then(|m| m.get(&WebModelKey::HeteroF19).cloned()),
            Some(WebModelLoadState::Dismissed)
        );
        mgr.ensure_hetero_model(HeteroNucleus::F19, &ctx);
        assert!(mgr.active_download().is_none());

        // Explicit retry clears the hidden flag so a later dismissal can show again.
        mgr.retry_model(WebModelKey::HeteroF19, &ctx);
        assert!(!mgr.is_dismissed_notice_closed(WebModelKey::HeteroF19));
    }

    #[test]
    fn test_stale_attempt_cannot_clobber_newer_retry_attempt() {
        let mgr = WebModelManager::new();
        let flag1 = Arc::new(AtomicBool::new(false));
        let flag2 = Arc::new(AtomicBool::new(false));
        if let Ok(mut attempts) = mgr.active_attempts.lock() {
            attempts.insert(
                WebModelKey::SmallMoleculeSuite,
                AttemptHandle {
                    attempt_id: 1,
                    cancel_flag: Arc::clone(&flag1),
                },
            );
        }
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(
                WebModelKey::SmallMoleculeSuite,
                WebModelLoadState::Downloading {
                    label: "attempt 1".to_string(),
                    loaded_bytes: 1024,
                    total_bytes: Some(4096),
                },
            );
        }

        // Cancel attempt 1, then start attempt 2 (Retry).
        mgr.cancel_download(WebModelKey::SmallMoleculeSuite);
        assert!(flag1.load(Ordering::Relaxed));
        if let Ok(mut attempts) = mgr.active_attempts.lock() {
            attempts.insert(
                WebModelKey::SmallMoleculeSuite,
                AttemptHandle {
                    attempt_id: 2,
                    cancel_flag: Arc::clone(&flag2),
                },
            );
        }
        if let Ok(mut map) = mgr.states.lock() {
            map.insert(
                WebModelKey::SmallMoleculeSuite,
                WebModelLoadState::Downloading {
                    label: "attempt 2".to_string(),
                    loaded_bytes: 2048,
                    total_bytes: Some(4096),
                },
            );
        }

        // Now stale attempt 1 finishes late with an error — must be ignored completely!
        let applied = mgr.finish_attempt(
            WebModelKey::SmallMoleculeSuite,
            1,
            Err("stale abort".to_string()),
        );
        assert!(!applied, "stale attempt 1 must not apply state updates");
        assert!(mgr.drain_completions().is_empty());
        assert!(mgr.active_download().is_some());

        // Cancelling now MUST still trip attempt 2's flag!
        mgr.cancel_download(WebModelKey::SmallMoleculeSuite);
        assert!(
            flag2.load(Ordering::Relaxed),
            "attempt 2 cancel flag must remain intact after stale attempt 1 exits"
        );
    }
}
