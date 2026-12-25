//! Lazy on-demand ML/HOSE model loader for `wasm32` builds without `embedded-models`,
//! plus the shared centered `egui` loading overlay helper.
//!
//! Provenance: Original clean-room Rust module using the standard browser Fetch API
//! (`ReadableStream` streaming with `arrayBuffer` fallback) and `egui::Area` centering.
//! On native desktop/CLI and default `embedded-models` builds, all model-ensure calls
//! are instant no-ops with zero network traffic.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use eframe::egui;
use nmr_core::chem_analyt::heteronuclei_nmrexp::HeteroNucleus;
use nmr_core::chem_render::RenderScene;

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
            Self::SmallMoleculeSuite => "Small-Molecule NMR Models (GNN + HOSE)",
            Self::HeteroF19 => "19F NMRexp GNN Model",
            Self::HeteroP31 => "31P NMRexp GNN Model",
            Self::HeteroB11 => "11B NMRexp GNN Model",
            Self::HeteroSi29 => "29Si NMRexp GNN Model",
        }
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

/// Thread-safe / wasm-safe manager coordinating lazy model fetches and UI progress.
#[derive(Clone, Default)]
pub struct WebModelManager {
    states: Arc<Mutex<BTreeMap<WebModelKey, WebModelLoadState>>>,
    completions: Arc<Mutex<Vec<WebModelCompletionEvent>>>,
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

    /// Returns the first actively downloading model group for displaying a centered overlay.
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

    /// Drain completion events emitted since the previous frame.
    pub fn drain_completions(&self) -> Vec<WebModelCompletionEvent> {
        let Ok(mut q) = self.completions.lock() else {
            return Vec::new();
        };
        std::mem::take(&mut *q)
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

    /// Retry downloading a previously failed model group.
    pub fn retry_model(&self, key: WebModelKey, ctx: &egui::Context) {
        #[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
        {
            if let Ok(mut map) = self.states.lock() {
                if matches!(map.get(&key), Some(WebModelLoadState::Failed(_))) {
                    map.insert(key, WebModelLoadState::Idle);
                }
            }
            self.start_if_idle(key, ctx);
        }
        #[cfg(not(all(target_arch = "wasm32", not(feature = "embedded-models"))))]
        {
            let _ = (key, ctx);
        }
    }

    /// Format byte counts compactly as `X.X MB` or `X.X / Y.Y MB`.
    pub fn format_download_detail(loaded_bytes: u64, total_bytes: Option<u64>) -> String {
        let loaded_mb = loaded_bytes as f64 / (1024.0 * 1024.0);
        match total_bytes {
            Some(total) if total > 0 => {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                format!("{loaded_mb:.1} / {total_mb:.1} MB downloaded")
            }
            _ => format!("{loaded_mb:.1} MB downloaded"),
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
        let mgr = self.clone();
        let egui_ctx = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = fetch_and_register_key(&mgr, key, &egui_ctx).await;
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
                    if let Ok(mut map) = mgr.states.lock() {
                        map.insert(key, WebModelLoadState::Failed(msg.clone()));
                    }
                    if let Ok(mut q) = mgr.completions.lock() {
                        q.push(WebModelCompletionEvent {
                            key,
                            ok: false,
                            detail: Some(msg),
                        });
                    }
                }
            }
            egui_ctx.request_repaint();
        });
    }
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
async fn fetch_and_register_key(
    mgr: &WebModelManager,
    key: WebModelKey,
    ctx: &egui::Context,
) -> Result<(), String> {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        is_hetero_gnn_loaded, register_hetero_gnn_bytes,
    };
    use nmr_core::chem_analyt::nmr_predict::{
        is_gnn_v2_loaded, is_hose_v2_loaded, is_train_scaffolds_v2_loaded, register_gnn_v2_bytes,
        register_hose_v2_bytes, register_train_scaffolds_v2_bytes,
    };

    match key {
        WebModelKey::SmallMoleculeSuite => {
            let items: &[(&str, &str, u64)] = &[
                ("./models/nmr_gnn_v2.bin", "1H/13C GNN v2", 5_429_070),
                ("./models/nmr_hose_v2.onmr", "1H/13C HOSE v2", 2_003_464),
                (
                    "./models/nmr_train_scaffolds_v2.bin",
                    "Train Scaffolds v2",
                    59_872,
                ),
            ];
            let expected_total: u64 = items.iter().map(|(_, _, sz)| *sz).sum();
            let mut completed_bytes: u64 = 0;

            for &(url, step_label, approx_size) in items {
                let already = match url {
                    "./models/nmr_gnn_v2.bin" => is_gnn_v2_loaded(),
                    "./models/nmr_hose_v2.onmr" => is_hose_v2_loaded(),
                    "./models/nmr_train_scaffolds_v2.bin" => is_train_scaffolds_v2_loaded(),
                    _ => false,
                };
                if already {
                    completed_bytes = completed_bytes.saturating_add(approx_size);
                    continue;
                }
                let base_loaded = completed_bytes;
                let bytes = fetch_bytes_streaming(url, ctx, |loaded, _total| {
                    if let Ok(mut map) = mgr.states.lock() {
                        map.insert(
                            key,
                            WebModelLoadState::Downloading {
                                label: format!("Fetching {step_label}"),
                                loaded_bytes: base_loaded.saturating_add(loaded),
                                total_bytes: Some(expected_total),
                            },
                        );
                    }
                })
                .await?;
                completed_bytes = completed_bytes.saturating_add(bytes.len() as u64);
                match url {
                    "./models/nmr_gnn_v2.bin" => {
                        register_gnn_v2_bytes(&bytes).map_err(|e| e.to_string())?;
                    }
                    "./models/nmr_hose_v2.onmr" => {
                        register_hose_v2_bytes(&bytes)?;
                    }
                    "./models/nmr_train_scaffolds_v2.bin" => {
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
            let (nucleus, url) = match key {
                WebModelKey::HeteroF19 => (HeteroNucleus::F19, "./models/nmr_gnn_19f_v1.bin"),
                WebModelKey::HeteroP31 => (HeteroNucleus::P31, "./models/nmr_gnn_31p_v1.bin"),
                WebModelKey::HeteroB11 => (HeteroNucleus::B11, "./models/nmr_gnn_11b_v1.bin"),
                WebModelKey::HeteroSi29 => (HeteroNucleus::Si29, "./models/nmr_gnn_29si_v1.bin"),
                WebModelKey::SmallMoleculeSuite => unreachable!(),
            };
            if is_hetero_gnn_loaded(nucleus) {
                return Ok(());
            }
            let bytes = fetch_bytes_streaming(url, ctx, |loaded, total| {
                if let Ok(mut map) = mgr.states.lock() {
                    map.insert(
                        key,
                        WebModelLoadState::Downloading {
                            label: key.display_label().to_string(),
                            loaded_bytes: loaded,
                            total_bytes: total,
                        },
                    );
                }
            })
            .await?;
            register_hetero_gnn_bytes(nucleus, &bytes).map_err(|e| e.to_string())
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "embedded-models")))]
async fn fetch_bytes_streaming<F>(
    url: &str,
    ctx: &egui::Context,
    mut on_progress: F,
) -> Result<Vec<u8>, String>
where
    F: FnMut(u64, Option<u64>),
{
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen_futures::JsFuture;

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

    let total_bytes = resp
        .headers()
        .get("content-length")
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0);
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
    let arr = js_sys::Uint8Array::new(&buf);
    let out = arr.to_vec();
    on_progress(out.len() as u64, Some(out.len() as u64));
    ctx.request_repaint();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_centered_loading_overlay_geometry() {
        fn find_text_rect(
            shapes: &[egui::epaint::ClippedShape],
            needle: &str,
        ) -> Option<egui::Rect> {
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
            "2.0 / 4.0 MB downloaded"
        );
        assert_eq!(
            WebModelManager::format_download_detail(512 * 1024, None),
            "0.5 MB downloaded"
        );
        let syms = ["C", "H", "F", "P", "F", "Si", "O"];
        let found = detect_hetero_nuclei_in_symbols(syms.into_iter());
        assert_eq!(
            found,
            vec![HeteroNucleus::F19, HeteroNucleus::P31, HeteroNucleus::Si29]
        );
    }
}
