//! Project Hub, Save Options, `#p=v1:` Share Link, Remote HTTPS Import Confirmation, and Crash
//! Recovery modal suite (`v0.20.2`, desktop & `wasm32`).
//!
//! Provenance: Clean-room original `egui` modal UX implementing the user-facing workflows of
//! `docs/specs/25-projects-save-files-and-shareable-starting-points.md`. All modals are pure
//! state machines decoupled from filesystem, network, and browser APIs: they emit typed
//! [`ProjectHubUiCommand`] values for the host workbench to execute.
//!
//! Scientific disclosure citation: Zender, C. S. (2016), "Bit Grooming: statistically accurate
//! precision-preserving quantization with compression, evaluated in the netCDF Operators (NCO,
//! v4.4.8+)", *Geosci. Model Dev.* 9, 3199-3211.

use eframe::egui;
use nmr_core::archive_io::{ArrayCodec, DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS};
use nmr_core::project::{
    builtin_starting_points, validate_remote_project_url as validate_core_remote_url, ProjectKind,
    SanitizeOptions, StartingPointInfo, StorageMode, ValidatedRemoteUrl,
    DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, SHARE_FRAGMENT_MAX_BYTES, SHARE_FRAGMENT_PREFIX,
    SHARE_FRAGMENT_WARN_BYTES,
};

use crate::project_io::{
    format_project_hash_fragment, parse_from_query_param, parse_project_hash_fragment,
    sanitize_download_filename, validate_remote_project_url as validate_io_remote_url,
    RecentProjectEntry, RecentProjectsStore, RecoverySnapshotMeta, UserFetchConfirmation,
    MAX_RECOVERY_SNAPSHOTS, MAX_REMOTE_FETCH_BYTES, URL_FRAGMENT_MAX_BYTES,
    URL_FRAGMENT_WARN_BYTES,
};
use crate::vnmrj_rail::draw_folder_tab;
use crate::workbench_mode::{TYPE_BODY_PX, TYPE_CAPTION_PX, TYPE_HEADER_PX};

/// Structured save dialog options emitted by [`SaveProjectModalState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveProjectRequest {
    pub title: String,
    pub description: String,
    pub authors: Vec<String>,
    pub tags: Vec<String>,
    pub kind: ProjectKind,
    pub storage_mode: StorageMode,
    /// When `true`, opt into lossy Zender (2016) alternating bit-grooming for `f32` spectra.
    pub lossy_bit_grooming: bool,
    /// Retained IEEE-754 `f32` mantissa bits when `lossy_bit_grooming == true` (default `12`).
    pub keep_mantissa_bits: u8,
    /// When `true`, strip absolute paths, authors, timestamps, and private notes before saving.
    pub sanitize_for_blind_review: bool,
    /// Normalized `.ferric` or `.ferric-template` filename derived from `title` and `kind`.
    pub suggested_filename: String,
}

impl SaveProjectRequest {
    /// Resolve the requested spectrum array codec for embedded `f32` arrays.
    pub const fn array_codec(&self) -> ArrayCodec {
        if self.lossy_bit_grooming {
            ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
                keep_mantissa_bits: self.keep_mantissa_bits,
            }
        } else {
            ArrayCodec::ShuffleDeltaDeflateF32
        }
    }

    /// Resolve blind-review sanitization options, if requested.
    pub fn sanitize_options(&self) -> Option<SanitizeOptions> {
        self.sanitize_for_blind_review
            .then(SanitizeOptions::default)
    }
}

/// Decoupled commands emitted by the project hub and sharing modals for the host app to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectHubUiCommand {
    OpenStarter(String),
    OpenRecent(String),
    TogglePinRecent(String),
    RemoveRecent(String),
    OpenFilePicker,
    ImportShareFragment(String),
    RequestRemoteUrl(String),
    SaveNow(SaveProjectRequest),
    RefreshSharePreview { base_url: String, sanitize: bool },
    CopyShareLink { base_url: String, sanitize: bool },
    ConfirmRemoteFetch(UserFetchConfirmation),
    CancelRemoteFetch,
    RecoverCrashSnapshot(String),
    DiscardCrashRecovery,
    RelinkSpectra,
}

/// Byte-budget classification for `#p=v1:` URL share fragments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareBudgetLevel {
    /// Strictly below `8 KiB` (`< 8_192` bytes) — safe across browsers and messaging tools.
    Ok,
    /// Between `8 KiB` and `64 KiB` inclusive (`8_192..=65_536` bytes) — amber warning.
    Warning,
    /// Strictly above `64 KiB` (`> 65_536` bytes) — red over-cap; recommend `.ferric` download.
    OverCap,
}

/// Classify a `#p=v1:` share fragment byte length against the 8 KiB warning and 64 KiB hard caps.
pub const fn classify_share_budget(byte_len: usize) -> ShareBudgetLevel {
    if byte_len < SHARE_FRAGMENT_WARN_BYTES {
        ShareBudgetLevel::Ok
    } else if byte_len <= SHARE_FRAGMENT_MAX_BYTES {
        ShareBudgetLevel::Warning
    } else {
        ShareBudgetLevel::OverCap
    }
}

/// Validate a remote project URL through both `nmr_core::project` and `crate::project_io`.
///
/// Running both validators enforces the strictest SSRF checks (including ambiguous numeric IPv4
/// forms, `.internal` hosts, CGNAT/documentation ranges, and port 0) while keeping parity with
/// [`UserFetchConfirmation::confirm`].
pub fn validate_remote_url_pair(raw_url: &str) -> Result<ValidatedRemoteUrl, String> {
    let validated = validate_core_remote_url(raw_url).map_err(|e| e.to_string())?;
    validate_io_remote_url(&validated.normalized_url).map_err(|e| e.to_string())?;
    Ok(validated)
}

// ============================================================================
// Shared Styling Helpers
// ============================================================================

struct ModalPalette {
    card_fill: egui::Color32,
    card_border: egui::Color32,
    badge_fill: egui::Color32,
    badge_fg: egui::Color32,
    ok_bg: egui::Color32,
    ok_fg: egui::Color32,
    warn_bg: egui::Color32,
    warn_fg: egui::Color32,
    err_bg: egui::Color32,
    err_fg: egui::Color32,
    track_bg: egui::Color32,
}

impl ModalPalette {
    fn from_visuals(visuals: &egui::Visuals) -> Self {
        if visuals.dark_mode {
            Self {
                card_fill: egui::Color32::from_rgb(18, 26, 40),
                card_border: egui::Color32::from_rgb(48, 64, 88),
                badge_fill: egui::Color32::from_rgb(14, 52, 74),
                badge_fg: egui::Color32::from_rgb(125, 211, 252),
                ok_bg: egui::Color32::from_rgb(16, 56, 36),
                ok_fg: egui::Color32::from_rgb(110, 231, 160),
                warn_bg: egui::Color32::from_rgb(64, 44, 12),
                warn_fg: egui::Color32::from_rgb(252, 211, 77),
                err_bg: egui::Color32::from_rgb(68, 24, 28),
                err_fg: egui::Color32::from_rgb(252, 165, 165),
                track_bg: egui::Color32::from_rgb(30, 41, 59),
            }
        } else {
            Self {
                card_fill: egui::Color32::from_rgb(248, 250, 252),
                card_border: egui::Color32::from_rgb(203, 213, 225),
                badge_fill: egui::Color32::from_rgb(224, 242, 254),
                badge_fg: egui::Color32::from_rgb(3, 105, 161),
                ok_bg: egui::Color32::from_rgb(220, 252, 231),
                ok_fg: egui::Color32::from_rgb(21, 128, 61),
                warn_bg: egui::Color32::from_rgb(254, 243, 199),
                warn_fg: egui::Color32::from_rgb(146, 64, 14),
                err_bg: egui::Color32::from_rgb(254, 226, 226),
                err_fg: egui::Color32::from_rgb(153, 27, 27),
                track_bg: egui::Color32::from_rgb(226, 232, 240),
            }
        }
    }
}

fn draw_badge(ui: &mut egui::Ui, text: &str, bg: egui::Color32, fg: egui::Color32) {
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(TYPE_CAPTION_PX)
                    .color(fg)
                    .strong(),
            );
        });
}

fn draw_notice_banner(
    ui: &mut egui::Ui,
    title: &str,
    body: &str,
    bg: egui::Color32,
    fg: egui::Color32,
) {
    egui::Frame::NONE
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(5.0)
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .size(TYPE_BODY_PX)
                    .color(fg)
                    .strong(),
            );
            if !body.is_empty() {
                ui.add_space(2.0);
                ui.label(egui::RichText::new(body).size(TYPE_CAPTION_PX).color(fg));
            }
        });
}

fn format_byte_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KiB ({bytes} B)", (bytes as f64) / 1024.0)
    } else {
        format!("{:.2} MiB ({bytes} B)", (bytes as f64) / (1024.0 * 1024.0))
    }
}

fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn strip_url_fragment(base: &str) -> &str {
    base.split('#').next().unwrap_or(base)
}

// ============================================================================
// 1. ProjectHubModalState
// ============================================================================

/// Active tab inside [`ProjectHubModalState`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProjectHubTab {
    #[default]
    StartingPoints,
    Recent,
    OpenImport,
}

impl ProjectHubTab {
    pub const ALL: [Self; 3] = [Self::StartingPoints, Self::Recent, Self::OpenImport];

    pub const fn label(self) -> &'static str {
        match self {
            Self::StartingPoints => "Starting Points",
            Self::Recent => "Recent",
            Self::OpenImport => "Open / Import",
        }
    }
}

/// Interactive Project Hub dialog presenting curated starting points, recent projects, and
/// file/link import controls.
#[derive(Clone, Debug, Default)]
pub struct ProjectHubModalState {
    pub open: bool,
    pub active_tab: ProjectHubTab,
    pub search_query: String,
    pub import_input: String,
    pub import_error: Option<String>,
    pub missing_spectra_count: usize,
}

impl ProjectHubModalState {
    /// Create a closed hub modal defaulted to the `Starting Points` tab.
    pub fn new() -> Self {
        Self::default()
    }

    /// Open the hub modal on the requested tab.
    pub fn open_tab(&mut self, tab: ProjectHubTab) {
        self.active_tab = tab;
        self.import_error = None;
        self.open = true;
    }

    /// Render the Project Hub modal window when `self.open == true` and collect emitted commands.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        recent: &RecentProjectsStore,
    ) -> Vec<ProjectHubUiCommand> {
        let mut cmds = Vec::new();
        if !self.open {
            return cmds;
        }

        let mut is_open = self.open;
        let esc_pressed =
            ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        if esc_pressed {
            is_open = false;
        }
        egui::Window::new("Project Hub")
            .id(egui::Id::unique("project_hub_modal_window"))
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(880.0)
            .default_height(780.0)
            .min_width(540.0)
            .min_height(420.0)
            .show(ctx, |ui| {
                let pal = ModalPalette::from_visuals(ui.visuals());

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("FERRIC Project Hub")
                            .size(TYPE_HEADER_PX)
                            .strong(),
                    );
                    ui.add_space(6.0);
                    draw_badge(ui, ".ferric v1", pal.badge_fill, pal.badge_fg);
                });
                ui.label(
                    egui::RichText::new(
                        "Open a curated NMR starting point, revisit recent projects, or import a .ferric file, #p=v1: share link, or public HTTPS URL.",
                    )
                    .size(TYPE_CAPTION_PX)
                    .weak(),
                );

                if self.missing_spectra_count > 0 {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(pal.warn_bg)
                        .stroke(egui::Stroke::new(1.0, pal.warn_fg.gamma_multiply(0.45)))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let noun = if self.missing_spectra_count == 1 {
                                    "linked spectrum is"
                                } else {
                                    "linked spectra are"
                                };
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} {noun} missing from disk.",
                                        self.missing_spectra_count
                                    ))
                                    .size(TYPE_BODY_PX)
                                    .color(pal.warn_fg)
                                    .strong(),
                                );
                                if ui.button("Relink Spectra").clicked() {
                                    cmds.push(ProjectHubUiCommand::RelinkSpectra);
                                }
                            });
                        });
                }

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for tab in ProjectHubTab::ALL {
                        let label = if tab == ProjectHubTab::Recent && !recent.is_empty() {
                            format!("{} ({})", tab.label(), recent.len())
                        } else {
                            tab.label().to_string()
                        };
                        if draw_folder_tab(ui, &label, self.active_tab == tab).clicked() {
                            self.active_tab = tab;
                            self.import_error = None;
                        }
                    }
                });
                ui.separator();

                match self.active_tab {
                    ProjectHubTab::StartingPoints => self.show_starting_points_tab(ui, &pal, &mut cmds),
                    ProjectHubTab::Recent => self.show_recent_tab(ui, &pal, recent, &mut cmds),
                    ProjectHubTab::OpenImport => self.show_open_import_tab(ui, &pal, &mut cmds),
                }
            });

        self.open = is_open;
        cmds
    }

    fn show_starting_points_tab(
        &mut self,
        ui: &mut egui::Ui,
        pal: &ModalPalette,
        cmds: &mut Vec<ProjectHubUiCommand>,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Filter:").size(TYPE_BODY_PX));
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .id_salt("project_hub_starter_search")
                    .hint_text("Search category, title, or tag (e.g. aspirin, backbone, DOSY)...")
                    .desired_width(340.0),
            );
            if !self.search_query.is_empty() && ui.button("Clear").clicked() {
                self.search_query.clear();
            }
        });
        ui.add_space(2.0);

        let query = self.search_query.trim().to_ascii_lowercase();
        let starters = builtin_starting_points();
        let filtered: Vec<StartingPointInfo> = starters
            .into_iter()
            .filter(|sp| starter_matches_query(sp, &query))
            .collect();

        let mut categories: Vec<String> = Vec::new();
        for sp in &filtered {
            if !categories.iter().any(|c| c == &sp.category) {
                categories.push(sp.category.clone());
            }
        }

        egui::ScrollArea::vertical()
            .id_salt("project_hub_starters_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if filtered.is_empty() {
                    ui.label(
                        egui::RichText::new("No starting points match your filter.")
                            .size(TYPE_BODY_PX)
                            .weak(),
                    );
                    return;
                }

                let avail = ui.available_width();
                let multi_cats: Vec<(String, Vec<&StartingPointInfo>)> = categories
                    .iter()
                    .map(|cat| {
                        let group: Vec<&StartingPointInfo> =
                            filtered.iter().filter(|sp| &sp.category == cat).collect();
                        (cat.clone(), group)
                    })
                    .filter(|(_, g)| g.len() > 1 || avail < 600.0)
                    .collect();
                let single_cats: Vec<(String, &StartingPointInfo)> = if avail >= 600.0 {
                    categories
                        .iter()
                        .filter_map(|cat| {
                            let group: Vec<&StartingPointInfo> =
                                filtered.iter().filter(|sp| &sp.category == cat).collect();
                            if group.len() == 1 {
                                Some((cat.clone(), group[0]))
                            } else {
                                None
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                for (category, group) in multi_cats {
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(format!("{category} ({})", group.len()))
                            .size(TYPE_BODY_PX)
                            .color(pal.badge_fg)
                            .strong(),
                    );

                    let col_count = if avail >= 600.0 { 2 } else { 1 };
                    for chunk in group.chunks(col_count) {
                        ui.columns(col_count, |cols| {
                            for (col_idx, sp) in chunk.iter().enumerate() {
                                draw_starter_card(&mut cols[col_idx], pal, sp, cmds);
                            }
                        });
                        ui.add_space(2.0);
                    }
                }

                if !single_cats.is_empty() {
                    ui.add_space(2.0);
                    let cols_n = single_cats.len().min(3);
                    for chunk in single_cats.chunks(cols_n) {
                        ui.columns(cols_n, |cols| {
                            for (col_idx, (category, sp)) in chunk.iter().enumerate() {
                                let col_ui = &mut cols[col_idx];
                                col_ui.label(
                                    egui::RichText::new(format!("{category} (1)"))
                                        .size(TYPE_BODY_PX)
                                        .color(pal.badge_fg)
                                        .strong(),
                                );
                                draw_starter_card(col_ui, pal, sp, cmds);
                            }
                        });
                        ui.add_space(2.0);
                    }
                }
            });
    }

    fn show_recent_tab(
        &mut self,
        ui: &mut egui::Ui,
        pal: &ModalPalette,
        recent: &RecentProjectsStore,
        cmds: &mut Vec<ProjectHubUiCommand>,
    ) {
        if recent.is_empty() {
            egui::Frame::group(ui.style())
                .fill(pal.card_fill)
                .stroke(egui::Stroke::new(1.0, pal.card_border))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(14, 12))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("No recent projects yet.")
                            .size(TYPE_BODY_PX)
                            .strong(),
                    );
                    ui.label(
                        egui::RichText::new(
                            "Open a .ferric file or launch one of the curated starting points to populate this list.",
                        )
                        .size(TYPE_CAPTION_PX)
                        .weak(),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Browse Starting Points").clicked() {
                            self.active_tab = ProjectHubTab::StartingPoints;
                        }
                        if ui.button("Open / Import").clicked() {
                            self.active_tab = ProjectHubTab::OpenImport;
                        }
                    });
                });
            return;
        }

        let pinned: Vec<&RecentProjectEntry> =
            recent.entries().iter().filter(|e| e.pinned).collect();
        let unpinned: Vec<&RecentProjectEntry> =
            recent.entries().iter().filter(|e| !e.pinned).collect();

        egui::ScrollArea::vertical()
            .id_salt("project_hub_recent_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if !pinned.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("Pinned ({})", pinned.len()))
                            .size(TYPE_BODY_PX)
                            .color(pal.badge_fg)
                            .strong(),
                    );
                    ui.add_space(2.0);
                    for entry in pinned {
                        draw_recent_row(ui, pal, entry, cmds);
                        ui.add_space(4.0);
                    }
                    ui.add_space(6.0);
                }

                if !unpinned.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("Recent ({})", unpinned.len()))
                            .size(TYPE_BODY_PX)
                            .color(pal.badge_fg)
                            .strong(),
                    );
                    ui.add_space(2.0);
                    for entry in unpinned {
                        draw_recent_row(ui, pal, entry, cmds);
                        ui.add_space(4.0);
                    }
                }
            });
    }

    fn show_open_import_tab(
        &mut self,
        ui: &mut egui::Ui,
        pal: &ModalPalette,
        cmds: &mut Vec<ProjectHubUiCommand>,
    ) {
        // File picker + drag-and-drop card
        egui::Frame::group(ui.style())
            .fill(pal.card_fill)
            .stroke(egui::Stroke::new(1.0, pal.card_border))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    egui::RichText::new("Open Local Project or Template")
                        .size(TYPE_BODY_PX)
                        .strong(),
                );
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(
                        "Drag and drop a .ferric or .ferric-template file onto the FERRIC window, or choose a file using the system dialog.",
                    )
                    .size(TYPE_CAPTION_PX)
                    .weak(),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Open .ferric / .ferric-template...").clicked() {
                        cmds.push(ProjectHubUiCommand::OpenFilePicker);
                    }
                    if ui
                        .button("Relink Spectra")
                        .on_hover_text(
                            "Locate moved linked spectra by filename and SHA-256 verification",
                        )
                        .clicked()
                    {
                        cmds.push(ProjectHubUiCommand::RelinkSpectra);
                    }
                });
            });

        ui.add_space(10.0);

        // Paste #p=v1: fragment or https:// URL card
        egui::Frame::group(ui.style())
            .fill(pal.card_fill)
            .stroke(egui::Stroke::new(1.0, pal.card_border))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    egui::RichText::new("Paste Share Link (#p=v1:) or Public HTTPS URL")
                        .size(TYPE_BODY_PX)
                        .strong(),
                );
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(
                        "Share fragments (#p=v1:...) decode locally with no server request. Remote HTTPS URLs always ask for explicit confirmation before downloading (25 MiB cap).",
                    )
                    .size(TYPE_CAPTION_PX)
                    .weak(),
                );
                ui.add_space(6.0);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.import_input)
                        .id_salt("project_hub_import_input")
                        .hint_text("#p=v1:... or https://example.org/study.ferric")
                        .desired_width((ui.available_width() - 104.0).max(240.0)),
                );
                let enter_pressed =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.button("Import").clicked() || enter_pressed {
                        self.submit_import_input(cmds);
                    }
                    if !self.import_input.is_empty() && ui.button("Clear").clicked() {
                        self.import_input.clear();
                        self.import_error = None;
                    }
                });

                if let Some(ref err) = self.import_error {
                    ui.add_space(6.0);
                    draw_notice_banner(ui, "Cannot Import Input", err, pal.err_bg, pal.err_fg);
                }
            });
    }

    fn submit_import_input(&mut self, cmds: &mut Vec<ProjectHubUiCommand>) {
        let trimmed = self.import_input.trim();
        if trimmed.is_empty() {
            self.import_error =
                Some("Paste a #p=v1: share link or a public https:// .ferric URL.".to_string());
            return;
        }

        if let Some(idx) = trimmed.find(SHARE_FRAGMENT_PREFIX) {
            let frag = &trimmed[idx..];
            match parse_project_hash_fragment(frag) {
                Ok(Some(_)) => {
                    self.import_error = None;
                    cmds.push(ProjectHubUiCommand::ImportShareFragment(frag.to_string()));
                }
                Ok(None) => {
                    self.import_error = Some("No valid #p=v1: payload found.".to_string());
                }
                Err(e) => {
                    self.import_error = Some(e);
                }
            }
            return;
        }

        if trimmed.starts_with("p=v1:") {
            let frag = format!("#{trimmed}");
            match parse_project_hash_fragment(&frag) {
                Ok(Some(_)) => {
                    self.import_error = None;
                    cmds.push(ProjectHubUiCommand::ImportShareFragment(frag));
                }
                Ok(None) => {
                    self.import_error = Some("No valid #p=v1: payload found.".to_string());
                }
                Err(e) => {
                    self.import_error = Some(e);
                }
            }
            return;
        }

        let candidate_url = if trimmed.starts_with('?') {
            match parse_from_query_param(trimmed) {
                Ok(Some(url)) => url,
                Ok(None) => {
                    self.import_error =
                        Some("Query string does not contain a ?from= parameter.".to_string());
                    return;
                }
                Err(e) => {
                    self.import_error = Some(e);
                    return;
                }
            }
        } else if let Some((_, search)) = trimmed.split_once("?from=") {
            match parse_from_query_param(&format!("?from={search}")) {
                Ok(Some(url)) => url,
                Ok(None) => trimmed.to_string(),
                Err(e) => {
                    self.import_error = Some(e);
                    return;
                }
            }
        } else {
            trimmed.to_string()
        };

        match validate_remote_url_pair(&candidate_url) {
            Ok(validated) => {
                self.import_error = None;
                cmds.push(ProjectHubUiCommand::RequestRemoteUrl(
                    validated.normalized_url,
                ));
            }
            Err(err) => {
                self.import_error = Some(err);
            }
        }
    }
}

fn starter_display_title(sp: &StartingPointInfo) -> &str {
    if sp.id == "protein-gb1-idp-hn" {
        "GB1 Backbone (56 aa)"
    } else {
        sp.title.as_str()
    }
}

fn starter_display_tags(sp: &StartingPointInfo) -> Vec<&str> {
    if sp.id == "protein-gb1-idp-hn" {
        sp.tags
            .iter()
            .filter(|t| t.as_str() != "idp")
            .map(String::as_str)
            .collect()
    } else {
        sp.tags.iter().map(String::as_str).collect()
    }
}

fn draw_starter_card(
    ui: &mut egui::Ui,
    pal: &ModalPalette,
    sp: &StartingPointInfo,
    cmds: &mut Vec<ProjectHubUiCommand>,
) {
    let title = starter_display_title(sp);
    let tags = starter_display_tags(sp);
    ui.push_id(sp.id.as_str(), |ui| {
        egui::Frame::group(ui.style())
            .fill(pal.card_fill)
            .stroke(egui::Stroke::new(1.0, pal.card_border))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.add(
                        egui::Label::new(egui::RichText::new(title).size(TYPE_BODY_PX).strong())
                            .wrap_mode(egui::TextWrapMode::Wrap),
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&sp.description)
                                .size(TYPE_CAPTION_PX)
                                .weak(),
                        )
                        .wrap_mode(egui::TextWrapMode::Wrap),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);
                        for tag in tags {
                            draw_badge(ui, tag, pal.badge_fill, pal.badge_fg);
                        }
                    });
                    ui.label(
                        egui::RichText::new(&sp.id)
                            .size(TYPE_CAPTION_PX)
                            .monospace()
                            .weak(),
                    );
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .button(format!("Launch {title}"))
                                .on_hover_text(format!("Open starting point {}", sp.id))
                                .clicked()
                            {
                                cmds.push(ProjectHubUiCommand::OpenStarter(sp.id.clone()));
                            }
                        });
                    });
                });
            });
    });
}

fn starter_matches_query(sp: &StartingPointInfo, query_lower: &str) -> bool {
    if query_lower.is_empty() {
        return true;
    }
    sp.id.to_ascii_lowercase().contains(query_lower)
        || starter_display_title(sp)
            .to_ascii_lowercase()
            .contains(query_lower)
        || sp.title.to_ascii_lowercase().contains(query_lower)
        || sp.category.to_ascii_lowercase().contains(query_lower)
        || sp.description.to_ascii_lowercase().contains(query_lower)
        || sp
            .tags
            .iter()
            .any(|t| t.to_ascii_lowercase().contains(query_lower))
}

fn draw_recent_row(
    ui: &mut egui::Ui,
    pal: &ModalPalette,
    entry: &RecentProjectEntry,
    cmds: &mut Vec<ProjectHubUiCommand>,
) {
    ui.push_id(entry.path_or_id.as_str(), |ui| {
        egui::Frame::group(ui.style())
            .fill(pal.card_fill)
            .stroke(egui::Stroke::new(1.0, pal.card_border))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.set_max_width((ui.available_width() - 210.0).max(180.0));
                        ui.horizontal_wrapped(|ui| {
                            if entry.pinned {
                                draw_badge(ui, "Pinned", pal.ok_bg, pal.ok_fg);
                            }
                            ui.label(
                                egui::RichText::new(&entry.title)
                                    .size(TYPE_BODY_PX)
                                    .strong(),
                            );
                            draw_badge(ui, &entry.kind, pal.badge_fill, pal.badge_fg);
                        });
                        let spectra_label = if entry.spectra_count == 1 {
                            "1 spectrum".to_string()
                        } else {
                            format!("{} spectra", entry.spectra_count)
                        };
                        let ts = if entry.updated_utc.is_empty() {
                            "unsaved date"
                        } else {
                            entry.updated_utc.as_str()
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "{}  |  {spectra_label}  |  {ts}",
                                entry.path_or_id
                            ))
                            .size(TYPE_CAPTION_PX)
                            .monospace()
                            .weak(),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let pin_label = if entry.pinned { "Unpin" } else { "Pin" };
                        if ui.button("Remove").clicked() {
                            cmds.push(ProjectHubUiCommand::RemoveRecent(entry.path_or_id.clone()));
                        }
                        if ui.button(pin_label).clicked() {
                            cmds.push(ProjectHubUiCommand::TogglePinRecent(
                                entry.path_or_id.clone(),
                            ));
                        }
                        if ui.button("Open").clicked() {
                            cmds.push(ProjectHubUiCommand::OpenRecent(entry.path_or_id.clone()));
                        }
                    });
                });
            });
    });
}

// ============================================================================
// 2. SaveProjectModalState
// ============================================================================

/// Save dialog state for exporting `.ferric` projects or `.ferric-template` lab templates.
#[derive(Clone, Debug)]
pub struct SaveProjectModalState {
    pub open: bool,
    pub title: String,
    pub description: String,
    pub authors_text: String,
    pub tags_text: String,
    pub kind: ProjectKind,
    pub storage_mode: StorageMode,
    pub lossy_bit_grooming: bool,
    pub keep_mantissa_bits: u8,
    pub sanitize_for_blind_review: bool,
    /// When `true` (always on `wasm32`), disables `StorageMode::Linked`.
    pub linked_mode_disabled: bool,
    /// On desktop, set when live in-memory spectra lack a backing file path on disk so `Linked`
    /// mode emits a prominent data-loss warning.
    pub has_unbacked_spectra_for_link: bool,
    pub validation_error: Option<String>,
}

impl Default for SaveProjectModalState {
    fn default() -> Self {
        Self {
            open: false,
            title: String::new(),
            description: String::new(),
            authors_text: String::new(),
            tags_text: String::new(),
            kind: ProjectKind::Project,
            storage_mode: StorageMode::AutoHybrid {
                max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
            },
            lossy_bit_grooming: false,
            keep_mantissa_bits: DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS,
            sanitize_for_blind_review: false,
            linked_mode_disabled: cfg!(target_arch = "wasm32"),
            has_unbacked_spectra_for_link: false,
            validation_error: None,
        }
    }
}

impl SaveProjectModalState {
    /// Create a closed save dialog initialized to lossless `Auto-Hybrid (25 MB)` project defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Populate fields from the active project and open the save dialog.
    pub fn open_with_defaults(
        &mut self,
        title: impl Into<String>,
        description: impl Into<String>,
        authors: &[String],
        tags: &[String],
        kind: ProjectKind,
        storage_mode: StorageMode,
    ) {
        self.title = title.into();
        self.description = description.into();
        self.authors_text = authors.join(", ");
        self.tags_text = tags.join(", ");
        self.kind = match kind {
            ProjectKind::Template => ProjectKind::Template,
            ProjectKind::Project | ProjectKind::StartingPoint => ProjectKind::Project,
        };
        self.storage_mode =
            if self.linked_mode_disabled && matches!(storage_mode, StorageMode::Linked) {
                StorageMode::AutoHybrid {
                    max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
                }
            } else {
                storage_mode
            };
        self.validation_error = None;
        self.open = true;
    }

    /// Construct a [`SaveProjectRequest`] from the current dialog state.
    pub fn build_request(&self) -> SaveProjectRequest {
        let title = self.title.trim().to_string();
        let is_template = matches!(self.kind, ProjectKind::Template);
        let storage_mode =
            if self.linked_mode_disabled && matches!(self.storage_mode, StorageMode::Linked) {
                StorageMode::AutoHybrid {
                    max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
                }
            } else {
                self.storage_mode
            };
        SaveProjectRequest {
            suggested_filename: sanitize_download_filename(&title, is_template),
            title,
            description: self.description.trim().to_string(),
            authors: parse_csv_list(&self.authors_text),
            tags: parse_csv_list(&self.tags_text),
            kind: self.kind,
            storage_mode,
            lossy_bit_grooming: self.lossy_bit_grooming,
            keep_mantissa_bits: self.keep_mantissa_bits,
            sanitize_for_blind_review: self.sanitize_for_blind_review,
        }
    }

    /// Render the Save Project modal window when `self.open == true` and collect emitted commands.
    pub fn show(&mut self, ctx: &egui::Context) -> Vec<ProjectHubUiCommand> {
        let mut cmds = Vec::new();
        if !self.open {
            return cmds;
        }

        let mut is_open = self.open;
        let mut should_close = false;
        egui::Window::new("Save Project")
            .id(egui::Id::unique("save_project_modal_window"))
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(580.0)
            .default_height(560.0)
            .min_width(440.0)
            .min_height(420.0)
            .show(ctx, |ui| {
                let pal = ModalPalette::from_visuals(ui.visuals());

                egui::ScrollArea::vertical()
                    .id_salt("save_project_scroll")
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // Metadata fields
                        egui::Grid::new("save_project_meta_grid")
                            .num_columns(2)
                            .spacing([10.0, 6.0])
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new("Title:").size(TYPE_BODY_PX));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.title)
                                        .id_salt("save_project_title_input")
                                        .hint_text("e.g. Ubiquitin 3D Backbone Assignment")
                                        .desired_width(360.0),
                                );
                                ui.end_row();

                                ui.label(egui::RichText::new("Description:").size(TYPE_BODY_PX));
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.description)
                                        .id_salt("save_project_desc_input")
                                        .hint_text("Notes on sample conditions, experiments, or assignment status")
                                        .desired_rows(2)
                                        .desired_width(360.0),
                                );
                                ui.end_row();

                                ui.label(egui::RichText::new("Authors:").size(TYPE_BODY_PX));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.authors_text)
                                        .id_salt("save_project_authors_input")
                                        .hint_text("Comma-separated names")
                                        .desired_width(360.0),
                                );
                                ui.end_row();

                                ui.label(egui::RichText::new("Tags:").size(TYPE_BODY_PX));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.tags_text)
                                        .id_salt("save_project_tags_input")
                                        .hint_text("e.g. protein, hsqc, backbone")
                                        .desired_width(360.0),
                                );
                                ui.end_row();
                            });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);

                        // Kind selection
                        ui.label(
                            egui::RichText::new("Document Kind")
                                .size(TYPE_BODY_PX)
                                .strong(),
                        );
                        ui.horizontal(|ui| {
                            if ui
                                .radio(
                                    !matches!(self.kind, ProjectKind::Template),
                                    "Project (.ferric)",
                                )
                                .clicked()
                            {
                                self.kind = ProjectKind::Project;
                            }
                            if ui
                                .radio(
                                    matches!(self.kind, ProjectKind::Template),
                                    "Lab Template (.ferric-template)",
                                )
                                .clicked()
                            {
                                self.kind = ProjectKind::Template;
                            }
                        });

                        ui.add_space(8.0);

                        // StorageMode selection
                        ui.label(
                            egui::RichText::new("Spectrum Storage Mode")
                                .size(TYPE_BODY_PX)
                                .strong(),
                        );
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .radio(
                                    matches!(self.storage_mode, StorageMode::AutoHybrid { .. }),
                                    "Auto-Hybrid 25 MB",
                                )
                                .on_hover_text(
                                    "Embed spectra up to 25 MB; link larger arrays with SHA-256 verification",
                                )
                                .clicked()
                            {
                                self.storage_mode = StorageMode::AutoHybrid {
                                    max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
                                };
                            }
                            if ui
                                .radio(
                                    matches!(self.storage_mode, StorageMode::Embedded),
                                    "Embedded",
                                )
                                .on_hover_text("Embed all spectrum arrays inside the archive")
                                .clicked()
                            {
                                self.storage_mode = StorageMode::Embedded;
                            }
                            if self.linked_mode_disabled
                                && matches!(self.storage_mode, StorageMode::Linked)
                            {
                                self.storage_mode = StorageMode::AutoHybrid {
                                    max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
                                };
                            }
                            let linked_btn = ui
                                .add_enabled(
                                    !self.linked_mode_disabled,
                                    egui::RadioButton::new(
                                        matches!(self.storage_mode, StorageMode::Linked),
                                        "Linked",
                                    ),
                                )
                                .on_hover_text(if self.linked_mode_disabled {
                                    "Linked mode requires desktop filesystem paths and is disabled in the browser"
                                } else {
                                    "Store relative links and SHA-256 digests only (smallest archive)"
                                });
                            if !self.linked_mode_disabled && linked_btn.clicked() {
                                self.storage_mode = StorageMode::Linked;
                            }
                            if ui
                                .radio(
                                    matches!(self.storage_mode, StorageMode::Compact),
                                    "Compact",
                                )
                                .on_hover_text(
                                    "Strip bulk arrays and preserve deterministic regeneration recipes",
                                )
                                .clicked()
                            {
                                self.storage_mode = StorageMode::Compact;
                            }
                        });
                        if self.linked_mode_disabled {
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(
                                    "Linked mode requires desktop filesystem paths and is disabled in the browser. Use Auto-Hybrid, Embedded, or Compact.",
                                )
                                .size(TYPE_CAPTION_PX)
                                .weak(),
                            );
                        } else if matches!(self.storage_mode, StorageMode::Linked)
                            && self.has_unbacked_spectra_for_link
                        {
                            ui.add_space(4.0);
                            draw_notice_banner(
                                ui,
                                "Warning — In-Memory Spectra Have No Backing Path on Disk",
                                "One or more loaded spectra do not have a backing file on disk. Saving in Linked mode will not embed raw arrays (recipe spectra are preserved). Use Embedded or Auto-Hybrid to keep all spectrum data.",
                                pal.warn_bg,
                                pal.warn_fg,
                            );
                        }

                        ui.add_space(8.0);

                        // Compression codec toggle with Zender (2016) accuracy disclosure
                        ui.label(
                            egui::RichText::new("Embedded f32 Array Compression")
                                .size(TYPE_BODY_PX)
                                .strong(),
                        );
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .radio(
                                    !self.lossy_bit_grooming,
                                    "Lossless (Shuffle-Delta-Deflate, bit-exact)",
                                )
                                .clicked()
                            {
                                self.lossy_bit_grooming = false;
                            }
                            if ui
                                .radio(
                                    self.lossy_bit_grooming,
                                    "Opt-in Zender 12-bit bit-grooming (lossy)",
                                )
                                .clicked()
                            {
                                self.lossy_bit_grooming = true;
                                self.keep_mantissa_bits = DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS;
                            }
                        });
                        if self.lossy_bit_grooming {
                            ui.add_space(4.0);
                            draw_notice_banner(
                                ui,
                                "Lossy Quantization Disclosure (Zender, 2016)",
                                "Retains 12 of 23 IEEE-754 f32 mantissa bits (~3.6 decimal digits; up to 2^-12 (≈ 2.44e-4) max relative error (mean bias ~1e-8)) using alternating bit-shaving/setting before XOR-shuffle Deflate. Not bit-exact; avoid for archival quantitative integration.",
                                pal.warn_bg,
                                pal.warn_fg,
                            );
                        } else {
                            ui.label(
                                egui::RichText::new(
                                    "Bit-exact IEEE-754 preservation recommended for archival NMR spectra.",
                                )
                                .size(TYPE_CAPTION_PX)
                                .weak(),
                            );
                        }

                        ui.add_space(8.0);

                        // Blind-review sanitization checkbox
                        ui.checkbox(
                            &mut self.sanitize_for_blind_review,
                            "Sanitize for blind review (strip absolute paths, authors, timestamps, private notes)",
                        );

                        ui.add_space(8.0);
                        let preview_name = sanitize_download_filename(
                            &self.title,
                            matches!(self.kind, ProjectKind::Template),
                        );
                        ui.label(
                            egui::RichText::new(format!("Output filename: {preview_name}"))
                                .size(TYPE_CAPTION_PX)
                                .monospace()
                                .weak(),
                        );

                        if let Some(ref err) = self.validation_error {
                            ui.add_space(6.0);
                            draw_notice_banner(
                                ui,
                                "Cannot Save Project",
                                err,
                                pal.err_bg,
                                pal.err_fg,
                            );
                        }
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Save Project").clicked() {
                            if self.title.trim().is_empty() {
                                self.validation_error =
                                    Some("Please enter a project title before saving.".to_string());
                            } else {
                                self.validation_error = None;
                                cmds.push(ProjectHubUiCommand::SaveNow(self.build_request()));
                                should_close = true;
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            should_close = true;
                        }
                    });
                });
            });

        self.open = is_open && !should_close;
        cmds
    }
}

// ============================================================================
// 3. ShareLinkModalState
// ============================================================================

/// Zero-server `#p=v1:` URL share modal with live byte-budget indicator and sanitization toggle.
#[derive(Clone, Debug)]
pub struct ShareLinkModalState {
    pub open: bool,
    pub base_url: String,
    pub fragment: String,
    pub sanitize: bool,
    /// Optional encoded byte length reported by `encode_share_fragment` when the fragment exceeds
    /// the 64 KiB cap and is not held verbatim in `fragment`.
    pub reported_fragment_bytes: Option<usize>,
    /// Non-empty when share-link encoding failed (prevents showing a misleading green badge).
    pub encode_error: Option<String>,
    pub status_message: Option<String>,
}

impl Default for ShareLinkModalState {
    fn default() -> Self {
        Self {
            open: false,
            base_url: "https://ferric.app/".to_string(),
            fragment: String::new(),
            sanitize: true,
            reported_fragment_bytes: None,
            encode_error: None,
            status_message: None,
        }
    }
}

impl ShareLinkModalState {
    /// Create a closed share-link modal with blind-review sanitization enabled by default.
    pub fn new() -> Self {
        Self::default()
    }

    /// Open the modal showing an encoded `#p=v1:` fragment (or an over-cap byte count).
    pub fn open_with_fragment(
        &mut self,
        base_url: impl Into<String>,
        fragment: impl Into<String>,
        reported_bytes: Option<usize>,
        sanitize: bool,
    ) {
        self.base_url = base_url.into();
        self.fragment = fragment.into();
        self.reported_fragment_bytes = reported_bytes;
        self.encode_error = None;
        self.sanitize = sanitize;
        self.status_message = None;
        self.open = true;
    }

    /// Open the modal in an explicit error / over-limit state with the attempted byte count when known.
    pub fn open_with_error(
        &mut self,
        base_url: impl Into<String>,
        error_msg: impl Into<String>,
        attempted_bytes: Option<usize>,
        sanitize: bool,
    ) {
        self.base_url = base_url.into();
        self.fragment.clear();
        self.reported_fragment_bytes = attempted_bytes;
        let msg = error_msg.into();
        self.encode_error = Some(msg.clone());
        self.sanitize = sanitize;
        self.status_message = Some(msg);
        self.open = true;
    }

    /// Effective byte length of the `#p=v1:` fragment used for the byte-budget meter.
    pub fn fragment_byte_len(&self) -> usize {
        self.reported_fragment_bytes.unwrap_or(self.fragment.len())
    }

    /// Classify the current fragment size (`< 8 KiB` green, `8-64 KiB` amber, `> 64 KiB` red).
    pub fn budget_level(&self) -> ShareBudgetLevel {
        classify_share_budget(self.fragment_byte_len())
    }

    /// Full share URL preview combining `base_url` (minus any existing fragment) with `fragment`.
    pub fn full_url_preview(&self) -> String {
        let base = strip_url_fragment(self.base_url.trim());
        if base.is_empty() {
            self.fragment.clone()
        } else {
            format!("{base}{}", self.fragment)
        }
    }

    /// Render the Share Link modal window when `self.open == true` and collect emitted commands.
    pub fn show(&mut self, ctx: &egui::Context) -> Vec<ProjectHubUiCommand> {
        let mut cmds = Vec::new();
        if !self.open {
            return cmds;
        }

        let mut is_open = self.open;
        let mut should_close = false;
        egui::Window::new("Share Project Link")
            .id(egui::Id::unique("share_link_modal_window"))
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(600.0)
            .default_height(410.0)
            .min_width(440.0)
            .min_height(300.0)
            .show(ctx, |ui| {
                let pal = ModalPalette::from_visuals(ui.visuals());
                let byte_len = self.fragment_byte_len();
                let level = classify_share_budget(byte_len);
                let has_encode_error = self.encode_error.is_some();

                let (bar_bg, bar_fg, status_title, status_body) = if level == ShareBudgetLevel::OverCap
                {
                    (
                        pal.err_bg,
                        pal.err_fg,
                        "Over 64 KiB Cap - Download .ferric Instead",
                        "This project exceeds the 64 KiB #p=v1: URL fragment limit. Download a .ferric project file to share it cleanly.",
                    )
                } else if let Some(ref err) = self.encode_error {
                    (
                        pal.err_bg,
                        pal.err_fg,
                        "Share Link Encoding Failed",
                        err.as_str(),
                    )
                } else {
                    match level {
                        ShareBudgetLevel::Ok => (
                            pal.ok_bg,
                            pal.ok_fg,
                            "Compact Share Link (< 8 KiB)",
                            "Safe to paste into browsers, email, and messaging apps with no server upload.",
                        ),
                        ShareBudgetLevel::Warning => (
                            pal.warn_bg,
                            pal.warn_fg,
                            "Large Share Link (8-64 KiB Warning)",
                            "Some browsers or chat apps may truncate long URL fragments. Consider downloading a .ferric file for reliable sharing.",
                        ),
                        ShareBudgetLevel::OverCap => unreachable!(),
                    }
                };

                ui.label(
                    egui::RichText::new("Zero-Server #p=v1: URL Fragment")
                        .size(TYPE_HEADER_PX)
                        .strong(),
                );
                ui.add_space(4.0);

                if ui
                    .checkbox(
                        &mut self.sanitize,
                        "Blind review: redact title & project ID",
                    )
                    .changed()
                {
                    cmds.push(ProjectHubUiCommand::RefreshSharePreview {
                        base_url: self.base_url.clone(),
                        sanitize: self.sanitize,
                    });
                }
                ui.label(
                    egui::RichText::new(
                        "Paths, authors, timestamps, private notes & secret keys are always stripped.",
                    )
                    .size(TYPE_CAPTION_PX)
                    .weak(),
                );

                ui.add_space(8.0);
                // Live byte-budget bar
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "Link size: {} / {}",
                            format_byte_size(byte_len),
                            format_byte_size(URL_FRAGMENT_MAX_BYTES)
                        ))
                        .size(TYPE_BODY_PX)
                        .strong(),
                    );
                });
                let bar_h = 12.0;
                let bar_w = ui.available_width().max(180.0);
                let (rect, _) = ui.allocate_exact_size(egui::vec2(bar_w, bar_h), egui::Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(rect, 4.0, pal.track_bg);
                let frac = (byte_len as f32 / URL_FRAGMENT_MAX_BYTES as f32).clamp(0.0, 1.0);
                if frac > 0.0 {
                    let fill_rect =
                        egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * frac, bar_h));
                    painter.rect_filled(fill_rect, 4.0, bar_fg);
                }
                let warn_x = rect.left()
                    + rect.width() * (URL_FRAGMENT_WARN_BYTES as f32 / URL_FRAGMENT_MAX_BYTES as f32);
                painter.line_segment(
                    [egui::pos2(warn_x, rect.top()), egui::pos2(warn_x, rect.bottom())],
                    egui::Stroke::new(1.5, ui.visuals().text_color().gamma_multiply(0.6)),
                );
                ui.label(
                    egui::RichText::new("Thresholds: 8 KiB warning marker  |  64 KiB hard cap")
                        .size(TYPE_CAPTION_PX)
                        .weak(),
                );

                ui.add_space(6.0);
                draw_notice_banner(ui, status_title, status_body, bar_bg, bar_fg);

                ui.add_space(8.0);
                ui.label(egui::RichText::new("URL Preview:").size(TYPE_BODY_PX));
                let preview = if level == ShareBudgetLevel::OverCap {
                    "(fragment exceeds 64 KiB hard limit - download a .ferric file instead)".to_string()
                } else if has_encode_error {
                    "(share link unavailable — resolve the error above or download a .ferric file)"
                        .to_string()
                } else {
                    let mut text = self.full_url_preview();
                    if text.len() > 280 {
                        let safe_end = text
                            .char_indices()
                            .take_while(|(i, _)| *i < 240)
                            .last()
                            .map(|(i, c)| i + c.len_utf8())
                            .unwrap_or(0);
                        text = format!("{}... ({} chars total)", &text[..safe_end], text.len());
                    }
                    text
                };
                egui::Frame::group(ui.style())
                    .fill(pal.card_fill)
                    .stroke(egui::Stroke::new(1.0, pal.card_border))
                    .corner_radius(5.0)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(preview)
                                    .size(TYPE_CAPTION_PX)
                                    .monospace(),
                            )
                            .wrap(),
                        );
                    });

                // Sanity badge from project_io::format_project_hash_fragment when payload is present.
                if level != ShareBudgetLevel::OverCap {
                    if let Some(payload) = self.fragment.strip_prefix(SHARE_FRAGMENT_PREFIX) {
                        if !payload.is_empty() {
                            if let Err(err) = format_project_hash_fragment(payload) {
                                ui.add_space(4.0);
                                draw_notice_banner(
                                    ui,
                                    "Fragment Format Warning",
                                    &err,
                                    pal.err_bg,
                                    pal.err_fg,
                                );
                            }
                        }
                    }
                }

                if let Some(ref msg) = self.status_message {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(msg)
                            .size(TYPE_CAPTION_PX)
                            .color(pal.badge_fg),
                    );
                }

                ui.add_space(10.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_copy = !has_encode_error
                            && level != ShareBudgetLevel::OverCap
                            && !self.fragment.is_empty();
                        if ui
                            .add_enabled(can_copy, egui::Button::new("Copy Share Link"))
                            .clicked()
                        {
                            let url = self.full_url_preview();
                            ctx.copy_text(url);
                            self.status_message = Some("Copied share link to clipboard.".to_string());
                            cmds.push(ProjectHubUiCommand::CopyShareLink {
                                base_url: self.base_url.clone(),
                                sanitize: self.sanitize,
                            });
                        }
                        if ui.button("Close").clicked() {
                            should_close = true;
                        }
                    });
                });
            });

        self.open = is_open && !should_close;
        cmds
    }
}

// ============================================================================
// 4. RemoteImportConfirmModal
// ============================================================================

/// Explicit-confirmation dialog for `?from=https://...` remote project imports.
///
/// Refuses non-HTTPS schemes, embedded credentials, `localhost`, loopback, private, link-local,
/// and ambiguous numeric IP addresses inline without exposing a confirmation button.
#[derive(Clone, Debug, Default)]
pub struct RemoteImportConfirmModal {
    pub open: bool,
    pub raw_url: String,
    pub last_error: Option<String>,
}

impl RemoteImportConfirmModal {
    /// Create a closed remote-import confirmation modal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Open the modal to inspect and validate `url` before any network request can occur.
    pub fn open_for_url(&mut self, url: impl Into<String>) {
        self.raw_url = url.into();
        self.last_error = None;
        self.open = true;
    }

    /// Validate `self.raw_url` against both core and GUI SSRF validators.
    pub fn validate(&self) -> Result<ValidatedRemoteUrl, String> {
        validate_remote_url_pair(&self.raw_url)
    }

    /// Render the confirmation modal when `self.open == true` and collect emitted commands.
    pub fn show(&mut self, ctx: &egui::Context) -> Vec<ProjectHubUiCommand> {
        let mut cmds = Vec::new();
        if !self.open {
            return cmds;
        }

        let mut is_open = self.open;
        let mut action_taken = false;
        let esc_pressed =
            ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        if esc_pressed {
            is_open = false;
        }
        let validation = self.validate();
        let window_title = if validation.is_ok() {
            "Confirm Remote Project Download"
        } else {
            "Remote URL Blocked"
        };

        egui::Window::new(window_title)
            .id(egui::Id::unique("remote_import_confirm_modal_window"))
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(540.0)
            .default_height(330.0)
            .min_width(420.0)
            .min_height(240.0)
            .show(ctx, |ui| {
                let pal = ModalPalette::from_visuals(ui.visuals());
                let max_mib = MAX_REMOTE_FETCH_BYTES / (1024 * 1024);

                match validation {
                    Ok(validated) => {
                        ui.label(
                            egui::RichText::new("External HTTPS Project Import")
                                .size(TYPE_HEADER_PX)
                                .strong(),
                        );
                        ui.add_space(6.0);

                        egui::Frame::group(ui.style())
                            .fill(pal.card_fill)
                            .stroke(egui::Stroke::new(1.0, pal.card_border))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                egui::Grid::new("remote_import_details_grid")
                                    .num_columns(2)
                                    .spacing([10.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.label(egui::RichText::new("Host:").size(TYPE_BODY_PX).strong());
                                        let host_display = match validated.port {
                                            Some(p) => format!("{}:{p}", validated.host),
                                            None => validated.host.clone(),
                                        };
                                        ui.label(
                                            egui::RichText::new(host_display)
                                                .size(TYPE_BODY_PX)
                                                .monospace()
                                                .color(pal.ok_fg),
                                        );
                                        ui.end_row();

                                        ui.label(egui::RichText::new("Path:").size(TYPE_BODY_PX).strong());
                                        ui.label(
                                            egui::RichText::new(&validated.path)
                                                .size(TYPE_CAPTION_PX)
                                                .monospace(),
                                        );
                                        ui.end_row();

                                        ui.label(
                                            egui::RichText::new("Download cap:")
                                                .size(TYPE_BODY_PX)
                                                .strong(),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{max_mib} MiB ({MAX_REMOTE_FETCH_BYTES} bytes)"
                                            ))
                                            .size(TYPE_CAPTION_PX)
                                            .monospace(),
                                        );
                                        ui.end_row();
                                    });
                            });

                        ui.add_space(8.0);
                        draw_notice_banner(
                            ui,
                            "Security Warning - Explicit Confirmation Required",
                            "FERRIC never downloads remote files automatically. Confirm only if you trust this HTTPS host. Redirects that downgrade from HTTPS are blocked, responses are capped at 25 MiB, and archives are verified before opening.",
                            pal.warn_bg,
                            pal.warn_fg,
                        );

                        if let Some(ref err) = self.last_error {
                            ui.add_space(6.0);
                            draw_notice_banner(
                                ui,
                                "Confirmation Error",
                                err,
                                pal.err_bg,
                                pal.err_fg,
                            );
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Download & Open").clicked() {
                                    match UserFetchConfirmation::confirm(
                                        &validated.normalized_url,
                                        true,
                                    ) {
                                        Ok(token) => {
                                            self.last_error = None;
                                            cmds.push(ProjectHubUiCommand::ConfirmRemoteFetch(
                                                token,
                                            ));
                                            action_taken = true;
                                        }
                                        Err(e) => {
                                            self.last_error = Some(e.to_string());
                                        }
                                    }
                                }
                                if ui.button("Cancel").clicked() {
                                    cmds.push(ProjectHubUiCommand::CancelRemoteFetch);
                                    action_taken = true;
                                }
                            });
                        });
                    }
                    Err(ref err_msg) => {
                        ui.label(
                            egui::RichText::new("Remote URL Blocked")
                                .size(TYPE_HEADER_PX)
                                .color(pal.err_fg)
                                .strong(),
                        );
                        ui.add_space(6.0);
                        draw_notice_banner(
                            ui,
                            "Refused Unsafe Remote URL",
                            err_msg,
                            pal.err_bg,
                            pal.err_fg,
                        );
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(
                                "Only public https:// URLs are permitted. Non-HTTPS schemes (http://, file://, data:), embedded credentials, localhost, loopback, private, and link-local addresses are refused.",
                            )
                            .size(TYPE_CAPTION_PX)
                            .weak(),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(format!("Requested URL: {}", self.raw_url))
                                .size(TYPE_CAPTION_PX)
                                .monospace()
                                .weak(),
                        );

                        ui.add_space(10.0);
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Cancel").clicked() {
                                    cmds.push(ProjectHubUiCommand::CancelRemoteFetch);
                                    action_taken = true;
                                }
                            });
                        });
                    }
                }
            });

        if !is_open && !action_taken {
            cmds.push(ProjectHubUiCommand::CancelRemoteFetch);
        }
        self.open = is_open && !action_taken;
        cmds
    }
}

// ============================================================================
// 5. CrashRecoveryModal
// ============================================================================

/// Recovery dialog listing up to [`MAX_RECOVERY_SNAPSHOTS`] (`3`) rotating autosave snapshots
/// after an unclean exit.
#[derive(Clone, Debug, Default)]
pub struct CrashRecoveryModal {
    pub open: bool,
    pub snapshots: Vec<RecoverySnapshotMeta>,
}

impl CrashRecoveryModal {
    /// Create a closed crash-recovery modal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Populate up to 3 rotating recovery snapshots ordered newest-first and open the modal.
    pub fn open_with_snapshots(&mut self, mut snapshots: Vec<RecoverySnapshotMeta>) {
        snapshots.sort_by_key(|b| std::cmp::Reverse(b.seq));
        snapshots.truncate(MAX_RECOVERY_SNAPSHOTS);
        self.snapshots = snapshots;
        self.open = true;
    }

    /// Render the Crash Recovery modal window when `self.open == true` and collect emitted commands.
    pub fn show(&mut self, ctx: &egui::Context) -> Vec<ProjectHubUiCommand> {
        let mut cmds = Vec::new();
        if !self.open {
            return cmds;
        }

        let mut ordered = self.snapshots.clone();
        ordered.sort_by_key(|b| std::cmp::Reverse(b.seq));
        ordered.truncate(MAX_RECOVERY_SNAPSHOTS);

        let mut is_open = self.open;
        let mut action_taken = false;
        egui::Window::new("Recover Unsaved Session")
            .id(egui::Id::unique("crash_recovery_modal_window"))
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(540.0)
            .default_height(360.0)
            .min_width(420.0)
            .min_height(240.0)
            .show(ctx, |ui| {
                let pal = ModalPalette::from_visuals(ui.visuals());

                draw_notice_banner(
                    ui,
                    "Previous Session Ended Unexpectedly",
                    "FERRIC found rotating autosave recovery snapshots. Restore the latest snapshot or discard them to start fresh.",
                    pal.warn_bg,
                    pal.warn_fg,
                );
                ui.add_space(8.0);

                if ordered.is_empty() {
                    ui.label(
                        egui::RichText::new("No recovery snapshots are available.")
                            .size(TYPE_BODY_PX)
                            .weak(),
                    );
                } else {
                    for (idx, snap) in ordered.iter().enumerate() {
                        ui.push_id((snap.slot, snap.seq, snap.filename.as_str()), |ui| {
                            egui::Frame::group(ui.style())
                                .fill(pal.card_fill)
                                .stroke(egui::Stroke::new(1.0, pal.card_border))
                                .corner_radius(6.0)
                                .inner_margin(egui::Margin::symmetric(10, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.set_max_width((ui.available_width() - 96.0).max(180.0));
                                            ui.horizontal_wrapped(|ui| {
                                                if idx == 0 {
                                                    draw_badge(ui, "Latest", pal.ok_bg, pal.ok_fg);
                                                }
                                                ui.label(
                                                    egui::RichText::new(&snap.title)
                                                        .size(TYPE_BODY_PX)
                                                        .strong(),
                                                );
                                                draw_badge(
                                                    ui,
                                                    &format!("Slot {}", snap.slot),
                                                    pal.badge_fill,
                                                    pal.badge_fg,
                                                );
                                            });
                                            let saved = if snap.saved_utc.is_empty() {
                                                "unknown timestamp"
                                            } else {
                                                snap.saved_utc.as_str()
                                            };
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{}  |  {}  |  {saved}  |  seq {}",
                                                    snap.filename,
                                                    format_byte_size(snap.byte_len),
                                                    snap.seq
                                                ))
                                                .size(TYPE_CAPTION_PX)
                                                .monospace()
                                                .weak(),
                                            );
                                            if let Some(ref src) = snap.source_path {
                                                ui.label(
                                                    egui::RichText::new(format!("Source: {src}"))
                                                        .size(TYPE_CAPTION_PX)
                                                        .weak(),
                                                );
                                            }
                                        });
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .button("Restore")
                                                    .on_hover_text(format!(
                                                        "Restore snapshot {}",
                                                        snap.filename
                                                    ))
                                                    .clicked()
                                                {
                                                    cmds.push(
                                                        ProjectHubUiCommand::RecoverCrashSnapshot(
                                                            snap.filename.clone(),
                                                        ),
                                                    );
                                                    action_taken = true;
                                                }
                                            },
                                        );
                                    });
                                });
                        });
                        ui.add_space(4.0);
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let has_latest = !ordered.is_empty();
                        if ui
                            .add_enabled(has_latest, egui::Button::new("Restore Latest"))
                            .clicked()
                        {
                            if let Some(latest) = ordered.first() {
                                cmds.push(ProjectHubUiCommand::RecoverCrashSnapshot(
                                    latest.filename.clone(),
                                ));
                                action_taken = true;
                            }
                        }
                        if ui.button("Discard").clicked() {
                            cmds.push(ProjectHubUiCommand::DiscardCrashRecovery);
                            action_taken = true;
                        }
                    });
                });
            });

        self.open = is_open && !action_taken;
        cmds
    }
}
