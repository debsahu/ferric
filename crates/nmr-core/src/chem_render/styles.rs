//! Publication typography styles, color palettes, and atom-label layout.
//!
//! # Provenance
//! Original clean-room Rust implementation informed by public chemical typography
//! conventions and open standards:
//! - ACS Style Guide (1996/2006) structure-drawing dimensions
//! - RSC, Wiley, Angewandte Chemie, and Nature graphical abstract sizing guidelines
//! - Standard CPK / Jmol element color conventions
//! - Standard IUPAC main-group neutral valence rules
//! - Spec 26 (`docs/specs/26-clean-room-2d-chem-engine.md`)

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum JournalStyle {
    #[default]
    Acs1996,
    Rsc,
    Jacs,
    Wiley,
    Angewandte,
    Nature,
    Presentation,
}

impl JournalStyle {
    pub const ALL: &'static [JournalStyle] = &[
        JournalStyle::Acs1996,
        JournalStyle::Rsc,
        JournalStyle::Jacs,
        JournalStyle::Wiley,
        JournalStyle::Angewandte,
        JournalStyle::Nature,
        JournalStyle::Presentation,
    ];

    pub fn name(self) -> &'static str {
        match self {
            JournalStyle::Acs1996 => "ACS Document 1996",
            JournalStyle::Rsc => "RSC",
            JournalStyle::Jacs => "JACS",
            JournalStyle::Wiley => "Wiley",
            JournalStyle::Angewandte => "Angewandte Chemie",
            JournalStyle::Nature => "Nature",
            JournalStyle::Presentation => "Presentation (16:9)",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            JournalStyle::Acs1996 => "acs-1996",
            JournalStyle::Rsc => "rsc",
            JournalStyle::Jacs => "jacs",
            JournalStyle::Wiley => "wiley",
            JournalStyle::Angewandte => "angewandte",
            JournalStyle::Nature => "nature",
            JournalStyle::Presentation => "presentation",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        let key = s.trim().to_ascii_lowercase().replace('_', "-");
        match key.as_str() {
            "acs-1996" | "acs1996" | "acs 1996" | "acs" | "acs document 1996" => {
                Some(JournalStyle::Acs1996)
            }
            "rsc" | "royal society of chemistry" => Some(JournalStyle::Rsc),
            "jacs" | "j. am. chem. soc." => Some(JournalStyle::Jacs),
            "wiley" | "wiley-vch" => Some(JournalStyle::Wiley),
            "angewandte" | "angewandte chemie" | "angew" | "anie" => Some(JournalStyle::Angewandte),
            "nature" => Some(JournalStyle::Nature),
            "presentation" | "presentation (16:9)" | "slide" | "slides" => {
                Some(JournalStyle::Presentation)
            }
            _ => None,
        }
    }

    pub fn to_style(self) -> DocumentStyle {
        DocumentStyle::from_preset(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl RgbaColor {
    pub const BLACK: Self = Self::rgb(0, 0, 0);
    pub const WHITE: Self = Self::rgb(255, 255, 255);
    pub const TRANSPARENT: Self = Self {
        r: 255,
        g: 255,
        b: 255,
        a: 0,
    };

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub fn from_hex(hex: &str) -> Option<Self> {
        let s = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
        if !s.is_ascii() {
            return None;
        }
        let bytes = s.as_bytes();
        let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
            Some((parse_hex_nibble(hi)? << 4) | parse_hex_nibble(lo)?)
        };
        match bytes.len() {
            3 => {
                let r = parse_hex_nibble(bytes[0])?;
                let g = parse_hex_nibble(bytes[1])?;
                let b = parse_hex_nibble(bytes[2])?;
                Some(Self::rgb(r * 17, g * 17, b * 17))
            }
            4 => {
                let r = parse_hex_nibble(bytes[0])?;
                let g = parse_hex_nibble(bytes[1])?;
                let b = parse_hex_nibble(bytes[2])?;
                let a = parse_hex_nibble(bytes[3])?;
                Some(Self::rgba(r * 17, g * 17, b * 17, a * 17))
            }
            6 => Some(Self::rgb(
                hex_byte(bytes[0], bytes[1])?,
                hex_byte(bytes[2], bytes[3])?,
                hex_byte(bytes[4], bytes[5])?,
            )),
            8 => Some(Self::rgba(
                hex_byte(bytes[0], bytes[1])?,
                hex_byte(bytes[2], bytes[3])?,
                hex_byte(bytes[4], bytes[5])?,
                hex_byte(bytes[6], bytes[7])?,
            )),
            _ => None,
        }
    }

    pub fn to_svg_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }

    pub fn to_pdf_rgb(self) -> [f64; 3] {
        [
            self.r as f64 / 255.0,
            self.g as f64 / 255.0,
            self.b as f64 / 255.0,
        ]
    }
}

fn parse_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub const INK_PALETTE: [(&str, RgbaColor); 9] = [
    ("Black", RgbaColor::rgb(0, 0, 0)),
    ("Slate", RgbaColor::rgb(51, 65, 85)),
    ("Crimson", RgbaColor::rgb(185, 28, 28)),
    ("Royal Blue", RgbaColor::rgb(29, 78, 216)),
    ("Forest", RgbaColor::rgb(21, 128, 61)),
    ("Purple", RgbaColor::rgb(109, 40, 217)),
    ("Amber", RgbaColor::rgb(180, 83, 9)),
    ("Teal", RgbaColor::rgb(15, 118, 110)),
    ("Magenta", RgbaColor::rgb(190, 24, 93)),
];

pub const HIGHLIGHT_PALETTE: [(&str, RgbaColor); 8] = [
    ("Yellow", RgbaColor::rgba(254, 240, 138, 180)),
    ("Mint", RgbaColor::rgba(187, 247, 208, 180)),
    ("Sky", RgbaColor::rgba(186, 230, 253, 180)),
    ("Rose", RgbaColor::rgba(254, 205, 211, 180)),
    ("Lavender", RgbaColor::rgba(221, 214, 254, 180)),
    ("Peach", RgbaColor::rgba(254, 215, 170, 180)),
    ("Aqua", RgbaColor::rgba(165, 243, 252, 180)),
    ("Gray", RgbaColor::rgba(226, 232, 240, 180)),
];

fn normalize_symbol(symbol: &str) -> String {
    let trimmed = symbol.trim();
    let mut chars = trimmed.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = String::with_capacity(trimmed.len());
            for c in first.to_uppercase() {
                out.push(c);
            }
            for c in chars {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
            out
        }
    }
}

pub fn element_cpk_color(symbol: &str) -> RgbaColor {
    match normalize_symbol(symbol).as_str() {
        "C" => RgbaColor::rgb(32, 32, 32),
        "H" => RgbaColor::rgb(102, 102, 102),
        "N" => RgbaColor::rgb(28, 78, 216),
        "O" => RgbaColor::rgb(218, 32, 32),
        "F" => RgbaColor::rgb(34, 168, 64),
        "Cl" => RgbaColor::rgb(22, 152, 42),
        "Br" => RgbaColor::rgb(148, 38, 32),
        "I" => RgbaColor::rgb(120, 22, 158),
        "S" => RgbaColor::rgb(196, 152, 0),
        "P" => RgbaColor::rgb(222, 108, 0),
        "B" => RgbaColor::rgb(200, 108, 96),
        "Si" => RgbaColor::rgb(156, 128, 92),
        "Se" => RgbaColor::rgb(208, 126, 0),
        "Te" => RgbaColor::rgb(186, 108, 24),
        "As" => RgbaColor::rgb(148, 96, 186),
        "Li" | "Na" | "K" | "Rb" | "Cs" => RgbaColor::rgb(128, 64, 210),
        "Be" | "Mg" | "Ca" | "Sr" | "Ba" => RgbaColor::rgb(64, 148, 32),
        "Fe" => RgbaColor::rgb(196, 86, 36),
        "Cu" => RgbaColor::rgb(184, 104, 48),
        "Zn" => RgbaColor::rgb(96, 104, 152),
        "Pd" | "Pt" | "Ni" => RgbaColor::rgb(42, 118, 148),
        "Ru" | "Rh" | "Ir" => RgbaColor::rgb(32, 124, 132),
        "Ag" | "Al" | "Sn" | "Pb" => RgbaColor::rgb(112, 120, 136),
        "Au" => RgbaColor::rgb(192, 148, 24),
        "Ti" | "Cr" | "Mn" | "Co" => RgbaColor::rgb(92, 112, 168),
        "Hg" => RgbaColor::rgb(128, 128, 154),
        "He" | "Ne" | "Ar" | "Kr" | "Xe" => RgbaColor::rgb(64, 172, 186),
        _ => RgbaColor::rgb(64, 64, 64),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PageSetup {
    pub width_pt: f64,
    pub height_pt: f64,
    pub margin_pt: f64,
}

impl PageSetup {
    pub const US_LETTER: Self = Self {
        width_pt: 612.0,
        height_pt: 792.0,
        margin_pt: 36.0,
    };

    pub const A4: Self = Self {
        width_pt: 595.0,
        height_pt: 842.0,
        margin_pt: 36.0,
    };

    pub const SLIDE_16_9: Self = Self {
        width_pt: 960.0,
        height_pt: 540.0,
        margin_pt: 36.0,
    };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentStyle {
    pub preset: JournalStyle,
    pub bond_length_pt: f64,
    pub line_width_pt: f64,
    pub bold_width_pt: f64,
    pub double_bond_spacing_pct: f64,
    pub terminal_double_inset_pt: f64,
    pub ring_double_inset_ratio: f64,
    pub hash_spacing_pt: f64,
    pub margin_width_pt: f64,
    pub atom_label_font: String,
    pub atom_label_size_pt: f64,
    pub atom_label_bold: bool,
    pub caption_font: String,
    pub caption_size_pt: f64,
    pub chain_angle_deg: f64,
    pub export_padding_pt: f64,
    pub color_by_element: bool,
    pub foreground: RgbaColor,
    pub background: Option<RgbaColor>,
    pub page: PageSetup,
}

impl Default for DocumentStyle {
    fn default() -> Self {
        Self::from_preset(JournalStyle::Acs1996)
    }
}

impl DocumentStyle {
    pub fn from_preset(preset: JournalStyle) -> Self {
        match preset {
            JournalStyle::Acs1996 => Self {
                preset,
                bond_length_pt: 14.4,
                line_width_pt: 0.6,
                bold_width_pt: 2.0,
                double_bond_spacing_pct: 18.0,
                terminal_double_inset_pt: 2.2,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 2.5,
                margin_width_pt: 1.6,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 10.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 10.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 6.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::US_LETTER,
            },
            JournalStyle::Rsc => Self {
                preset,
                bond_length_pt: 12.2,
                line_width_pt: 0.45,
                bold_width_pt: 1.6,
                double_bond_spacing_pct: 20.0,
                terminal_double_inset_pt: 1.8,
                ring_double_inset_ratio: 0.78,
                hash_spacing_pt: 2.0,
                margin_width_pt: 1.3,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 7.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 8.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 5.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::A4,
            },
            JournalStyle::Jacs => Self {
                preset,
                bond_length_pt: 14.4,
                line_width_pt: 0.6,
                bold_width_pt: 2.0,
                double_bond_spacing_pct: 18.0,
                terminal_double_inset_pt: 2.2,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 2.4,
                margin_width_pt: 1.6,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 10.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 10.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 6.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::US_LETTER,
            },
            JournalStyle::Wiley => Self {
                preset,
                bond_length_pt: 17.0,
                line_width_pt: 0.75,
                bold_width_pt: 2.6,
                double_bond_spacing_pct: 18.0,
                terminal_double_inset_pt: 2.5,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 2.6,
                margin_width_pt: 2.0,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 12.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 12.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 6.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::A4,
            },
            JournalStyle::Angewandte => Self {
                preset,
                bond_length_pt: 17.0,
                line_width_pt: 0.8,
                bold_width_pt: 2.6,
                double_bond_spacing_pct: 18.0,
                terminal_double_inset_pt: 2.5,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 2.6,
                margin_width_pt: 2.0,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 12.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 12.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 6.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::A4,
            },
            JournalStyle::Nature => Self {
                preset,
                bond_length_pt: 10.8,
                line_width_pt: 0.5,
                bold_width_pt: 1.6,
                double_bond_spacing_pct: 20.0,
                terminal_double_inset_pt: 1.6,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 2.0,
                margin_width_pt: 1.2,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 6.0,
                atom_label_bold: false,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 6.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 5.0,
                color_by_element: false,
                foreground: RgbaColor::BLACK,
                background: Some(RgbaColor::WHITE),
                page: PageSetup::A4,
            },
            JournalStyle::Presentation => Self {
                preset,
                bond_length_pt: 28.0,
                line_width_pt: 1.6,
                bold_width_pt: 4.5,
                double_bond_spacing_pct: 20.0,
                terminal_double_inset_pt: 4.0,
                ring_double_inset_ratio: 0.80,
                hash_spacing_pt: 4.0,
                margin_width_pt: 3.0,
                atom_label_font: "Helvetica".to_string(),
                atom_label_size_pt: 18.0,
                atom_label_bold: true,
                caption_font: "Helvetica".to_string(),
                caption_size_pt: 16.0,
                chain_angle_deg: 120.0,
                export_padding_pt: 12.0,
                color_by_element: true,
                foreground: RgbaColor::rgb(15, 23, 42),
                background: Some(RgbaColor::WHITE),
                page: PageSetup::SLIDE_16_9,
            },
        }
    }

    pub fn with_scale(&self, k: f64) -> Self {
        let s = if k.is_finite() { k.max(1e-6) } else { 1.0 };
        let mut out = self.clone();
        out.bond_length_pt *= s;
        out.line_width_pt *= s;
        out.bold_width_pt *= s;
        out.terminal_double_inset_pt *= s;
        out.hash_spacing_pt *= s;
        out.margin_width_pt *= s;
        out.atom_label_size_pt *= s;
        out.caption_size_pt *= s;
        out.export_padding_pt *= s;
        out
    }

    pub fn double_bond_spacing_pt(&self) -> f64 {
        self.bond_length_pt * self.double_bond_spacing_pct * 0.01
    }

    pub fn wedge_wide_width_pt(&self) -> f64 {
        self.bold_width_pt
    }

    pub fn wedge_tip_width_pt(&self) -> f64 {
        self.line_width_pt
    }

    pub fn hash_count(&self, bond_len_pt: f64) -> usize {
        if !bond_len_pt.is_finite() {
            return 3;
        }
        let spacing = self.hash_spacing_pt.max(0.25);
        ((bond_len_pt / spacing).round() as isize).clamp(3, 64) as usize
    }

    /// Strict gap between a clipped bond end and its adjacent atom label box.
    /// Always strictly greater than `margin_width_pt`.
    pub fn label_clearance_pt(&self) -> f64 {
        self.margin_width_pt + 0.5 * self.line_width_pt.max(0.2)
    }

    pub fn ring_inner_trim_pt(&self, theta_rad: f64) -> f64 {
        let d = self.double_bond_spacing_pt();
        let theta = theta_rad.clamp(0.2, PI - 0.1);
        let tan_half = (0.5 * theta).tan();
        if tan_half.abs() < 1e-6 {
            0.0
        } else {
            (d / tan_half).max(0.0)
        }
    }

    pub fn color_for_element(&self, symbol: &str, override_color: Option<RgbaColor>) -> RgbaColor {
        if let Some(c) = override_color {
            c
        } else if self.color_by_element {
            element_cpk_color(symbol)
        } else {
            self.foreground
        }
    }

    pub fn cap_height_pt(&self) -> f64 {
        self.atom_label_size_pt * 0.72
    }

    pub fn subscript_size_pt(&self) -> f64 {
        self.atom_label_size_pt * 0.70
    }

    pub fn subscript_drop_pt(&self) -> f64 {
        self.atom_label_size_pt * 0.22
    }

    pub fn superscript_size_pt(&self) -> f64 {
        self.atom_label_size_pt * 0.70
    }

    pub fn superscript_rise_pt(&self) -> f64 {
        self.atom_label_size_pt * 0.42
    }

    pub fn stacked_pitch_pt(&self) -> f64 {
        self.atom_label_size_pt * 1.15
    }
}

pub fn is_h_first_element(el: &str) -> bool {
    matches!(
        normalize_symbol(el).as_str(),
        "O" | "S" | "Se" | "Te" | "Po" | "F" | "Cl" | "Br" | "I" | "At"
    )
}

pub fn implicit_hydrogens(
    element: &str,
    charge: i8,
    bond_order_sum: f64,
    radical_electrons: u8,
) -> u8 {
    let norm = normalize_symbol(element);
    let safe_bo = if bond_order_sum.is_finite() {
        bond_order_sum.max(0.0)
    } else {
        0.0
    };
    let occupied = safe_bo.ceil() as i32 + radical_electrons as i32;
    let ch = charge as i32;

    let base_valences: &[i32] = match norm.as_str() {
        "H" => &[1],
        "B" => &[3],
        "C" => &[4],
        "Si" | "Ge" | "Sn" | "Pb" => &[4],
        "N" => &[3],
        "P" | "As" => &[3, 5],
        "O" => &[2],
        "S" | "Se" | "Te" => &[2, 4, 6],
        "F" => &[1],
        "Cl" | "Br" | "I" | "At" => &[1, 3, 5, 7],
        _ => return 0,
    };

    for &v in base_valences {
        let eff = match norm.as_str() {
            "C" | "Si" | "Ge" | "Sn" | "Pb" | "H" => v - ch.abs(),
            "B" => v - ch,
            _ => v + ch,
        };
        if eff >= occupied {
            return (eff - occupied).max(0) as u8;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LabelDirection {
    LeftToRight,
    RightToLeft,
    StackedAbove,
    StackedBelow,
    Centered,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptKind {
    Normal,
    Subscript,
    Superscript,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelToken {
    pub text: String,
    pub script: ScriptKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormattedAtomLabel {
    pub direction: LabelDirection,
    pub plain: String,
    pub tokens: Vec<LabelToken>,
    pub anchor_token_index: usize,
    pub min_x_pt: f64,
    pub max_x_pt: f64,
    pub min_y_pt: f64,
    pub max_y_pt: f64,
}

impl FormattedAtomLabel {
    pub fn clearance_box_pt(&self, style: &DocumentStyle) -> [f64; 4] {
        let m = style.label_clearance_pt();
        [
            self.min_x_pt - m,
            self.min_y_pt - m,
            self.max_x_pt + m,
            self.max_y_pt + m,
        ]
    }
}

pub fn char_advance_em(ch: char) -> f64 {
    match ch {
        ' ' => 0.28,
        'i' | 'l' | 'I' | '.' | ',' | ':' | ';' | '!' | '|' | '\'' => 0.28,
        'j' => 0.30,
        'f' | 't' | 'r' | '(' | ')' | '[' | ']' | '{' | '}' => 0.34,
        'm' | 'w' => 0.80,
        'M' | 'W' => 0.88,
        'J' | 'L' => 0.54,
        'C' | 'D' | 'G' | 'H' | 'N' | 'O' | 'Q' | 'R' | 'U' => 0.72,
        'A' | 'B' | 'E' | 'F' | 'K' | 'P' | 'S' | 'T' | 'V' | 'X' | 'Y' | 'Z' => 0.66,
        '0'..='9' => 0.56,
        '+' | '-' | '−' | '=' | '·' | '•' => 0.54,
        _ if ch.is_ascii_lowercase() => 0.52,
        _ if ch.is_ascii_uppercase() => 0.68,
        _ => 0.56,
    }
}

pub fn text_advance_pt(s: &str, font_size_pt: f64) -> f64 {
    s.chars().map(char_advance_em).sum::<f64>() * font_size_pt
}

fn push_token(out: &mut Vec<LabelToken>, script: ScriptKind, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.script == script {
            last.text.push_str(text);
            return;
        }
    }
    out.push(LabelToken {
        text: text.to_string(),
        script,
    });
}

/// Check whether `chars` matches `<Element><Digits><Sign>` (e.g. `Fe3+`, `Ca2+`).
fn is_lone_element_charge(chars: &[char], digit_start: usize) -> bool {
    if digit_start == 0 || digit_start > 2 {
        return false;
    }
    if !chars[0].is_ascii_uppercase() {
        return false;
    }
    if digit_start == 2 && !chars[1].is_ascii_lowercase() {
        return false;
    }
    true
}

pub fn tokenize_chemical_formula(text: &str) -> Vec<LabelToken> {
    let mut out = Vec::new();
    let trimmed = text.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if (ch == '_' || ch == '^') && i + 1 < chars.len() {
            let script = if ch == '_' {
                ScriptKind::Subscript
            } else {
                ScriptKind::Superscript
            };
            i += 1;
            if chars[i] == '{' {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i] != '}' {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                push_token(&mut out, script, &s);
                if i < chars.len() && chars[i] == '}' {
                    i += 1;
                }
            } else {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric()
                        || chars[i] == '+'
                        || chars[i] == '-'
                        || chars[i] == '−')
                {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                push_token(&mut out, script, &s);
            }
            continue;
        }

        // Skip whitespace directly preceding a trailing charge like `SO4 2-` or `NH4 +`.
        if ch == ' ' {
            let mut k = i + 1;
            while k < chars.len() && chars[k].is_ascii_digit() {
                k += 1;
            }
            if k < chars.len()
                && k + 1 == chars.len()
                && (chars[k] == '+' || chars[k] == '-' || chars[k] == '−')
            {
                let charge_str: String = chars[(i + 1)..=k].iter().collect();
                push_token(&mut out, ScriptKind::Superscript, &charge_str);
                i = k + 1;
                continue;
            }
        }

        if ch.is_ascii_digit() {
            let prev_char = (i > 0).then(|| chars[i - 1]);
            let prev_is_formula_unit =
                prev_char.is_some_and(|pc| pc.is_ascii_alphabetic() || pc == ')' || pc == ']');
            if prev_is_formula_unit {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let has_trailing_sign = i < chars.len()
                    && i + 1 == chars.len()
                    && (chars[i] == '+' || chars[i] == '-' || chars[i] == '−');
                // A digit run before a trailing sign is a charge ONLY for:
                // (a) a lone element (`Fe3+`, `Ca2+`),
                // (b) right after `]` (`[Fe(CN)6]3-`), or
                // (c) after space/`^` (handled above).
                // Otherwise (`NH4+`, `NH3+`, `CH3CO2-`), digits are subscript and sign is charge 1.
                let is_charge = has_trailing_sign
                    && (prev_char == Some(']') || is_lone_element_charge(&chars, start));
                if is_charge {
                    let s: String = chars[start..=i].iter().collect();
                    push_token(&mut out, ScriptKind::Superscript, &s);
                    i += 1;
                } else {
                    let s: String = chars[start..i].iter().collect();
                    push_token(&mut out, ScriptKind::Subscript, &s);
                }
                continue;
            }
        }

        if (ch == '+' || ch == '-' || ch == '−') && i + 1 == chars.len() && i > 0 {
            let mut s = String::new();
            s.push(ch);
            push_token(&mut out, ScriptKind::Superscript, &s);
            i += 1;
            continue;
        }

        let mut s = String::new();
        s.push(ch);
        push_token(&mut out, ScriptKind::Normal, &s);
        i += 1;
    }
    out
}

fn format_charge_text(charge: i8) -> Option<String> {
    if charge == 0 {
        None
    } else if charge == 1 {
        Some("+".to_string())
    } else if charge == -1 {
        Some("−".to_string())
    } else if charge > 1 {
        Some(format!("{charge}+"))
    } else {
        Some(format!("{}−", charge.unsigned_abs()))
    }
}

fn reverse_condensed_group(s: &str) -> String {
    match s {
        "CO2H" => "HO2C".to_string(),
        "COOH" => "HOOC".to_string(),
        "CO2Me" => "MeO2C".to_string(),
        "CO2Et" => "EtO2C".to_string(),
        "CO2Pr" => "PrO2C".to_string(),
        "CO2iPr" => "iPrO2C".to_string(),
        "CO2Bu" => "BuO2C".to_string(),
        "CO2tBu" => "tBuO2C".to_string(),
        "CO2Bn" => "BnO2C".to_string(),
        "CO2-" | "CO2−" => "−O2C".to_string(),
        "OMe" => "MeO".to_string(),
        "OEt" => "EtO".to_string(),
        "OPr" => "PrO".to_string(),
        "OiPr" => "iPrO".to_string(),
        "OBu" => "BuO".to_string(),
        "OtBu" => "tBuO".to_string(),
        "OBn" => "BnO".to_string(),
        "OAc" => "AcO".to_string(),
        "OTs" => "TsO".to_string(),
        "OTf" => "TfO".to_string(),
        "OMs" => "MsO".to_string(),
        "OTBS" => "TBSO".to_string(),
        "OTMS" => "TMSO".to_string(),
        "OCF3" => "F3CO".to_string(),
        "OH" => "HO".to_string(),
        "NO2" => "O2N".to_string(),
        "NO" => "ON".to_string(),
        "NH2" => "H2N".to_string(),
        "NH3+" => "H3N+".to_string(),
        "NHMe" => "MeHN".to_string(),
        "NHEt" => "EtHN".to_string(),
        "NHAc" => "AcHN".to_string(),
        "NHBoc" => "BocHN".to_string(),
        "NHCbz" => "CbzHN".to_string(),
        "NHFmoc" => "FmocHN".to_string(),
        "NMe2" => "Me2N".to_string(),
        "NEt2" => "Et2N".to_string(),
        "N3" => "N3".to_string(),
        "CN" => "NC".to_string(),
        "NC" => "CN".to_string(),
        "CHO" => "OHC".to_string(),
        "CF3" => "F3C".to_string(),
        "CCl3" => "Cl3C".to_string(),
        "CBr3" => "Br3C".to_string(),
        "CH3" => "H3C".to_string(),
        "CH2OH" => "HOCH2".to_string(),
        "CH2NH2" => "H2NCH2".to_string(),
        "CH2SH" => "HSCH2".to_string(),
        "SO2Me" => "MeO2S".to_string(),
        "SO2Et" => "EtO2S".to_string(),
        "SO2Ph" => "PhO2S".to_string(),
        "SO2NH2" => "H2NO2S".to_string(),
        "SO3H" => "HO3S".to_string(),
        "SO3-" | "SO3−" => "−O3S".to_string(),
        "SH" => "HS".to_string(),
        "SMe" => "MeS".to_string(),
        "SEt" => "EtS".to_string(),
        "SCF3" => "F3CS".to_string(),
        "PO3H2" => "H2O3P".to_string(),
        "B(OH)2" => "(HO)2B".to_string(),
        "SiMe3" => "Me3Si".to_string(),
        "SnBu3" => "Bu3Sn".to_string(),
        "CONH2" => "H2NOC".to_string(),
        "C(O)NH2" => "H2N(O)C".to_string(),
        "C(O)Me" => "Me(O)C".to_string(),
        "O2CCH3" => "H3CCO2".to_string(),
        _ => s.to_string(),
    }
}

fn token_advance_pt(tok: &LabelToken, style: &DocumentStyle) -> f64 {
    let sz = match tok.script {
        ScriptKind::Normal => style.atom_label_size_pt,
        ScriptKind::Subscript => style.subscript_size_pt(),
        ScriptKind::Superscript => style.superscript_size_pt(),
    };
    text_advance_pt(&tok.text, sz)
}

/// Determine label placement direction from normalized bond directions (mol coords, y up).
///
/// Rules (Spec 26 / R3 review):
/// - If neighbors exist on BOTH left and right of the atom, stack H strictly vertically
///   (`StackedAbove` or `StackedBelow`) on the open side so no bond strikes through H.
/// - For 2+ neighbors in general, pick the center of the widest open angular gap.
/// - For a single bond, expand directly away from the bond.
fn pick_direction(element: &str, bond_dirs_mol: &[[f64; 2]]) -> LabelDirection {
    let mut dirs: Vec<[f64; 2]> = Vec::new();
    for &[dx, dy] in bond_dirs_mol {
        if !dx.is_finite() || !dy.is_finite() {
            continue;
        }
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-9 {
            dirs.push([dx / len, dy / len]);
        }
    }
    if dirs.is_empty() {
        return if is_h_first_element(element) {
            LabelDirection::RightToLeft
        } else {
            LabelDirection::Centered
        };
    }

    if dirs.len() == 1 {
        let [ux, uy] = dirs[0];
        return if ux.abs() >= uy.abs() * 0.85 {
            if ux > 0.0 {
                LabelDirection::RightToLeft
            } else {
                LabelDirection::LeftToRight
            }
        } else if uy > 0.0 {
            LabelDirection::StackedBelow
        } else {
            LabelDirection::StackedAbove
        };
    }

    let has_left = dirs.iter().any(|&[ux, _]| ux < -0.15);
    let has_right = dirs.iter().any(|&[ux, _]| ux > 0.15);
    if has_left && has_right {
        let sy: f64 = dirs.iter().map(|&[_, uy]| uy).sum();
        return if sy > 0.0 {
            LabelDirection::StackedBelow
        } else {
            LabelDirection::StackedAbove
        };
    }

    // Widest angular gap among 2+ neighbors.
    let mut angles: Vec<f64> = dirs.iter().map(|&[ux, uy]| uy.atan2(ux)).collect();
    angles.sort_by(f64::total_cmp);
    let mut best_gap = -1.0;
    let mut best_mid = 0.0;
    let n = angles.len();
    for i in 0..n {
        let a = angles[i];
        let b = if i + 1 < n {
            angles[i + 1]
        } else {
            angles[0] + 2.0 * PI
        };
        let gap = b - a;
        if gap > best_gap {
            best_gap = gap;
            best_mid = a + 0.5 * gap;
        }
    }
    let ox = best_mid.cos();
    let oy = best_mid.sin();
    if ox.abs() >= oy.abs() {
        if ox >= 0.0 {
            LabelDirection::LeftToRight
        } else {
            LabelDirection::RightToLeft
        }
    } else if oy >= 0.0 {
        LabelDirection::StackedAbove
    } else {
        LabelDirection::StackedBelow
    }
}

fn split_leading_element(s: &str) -> Option<(&str, &str)> {
    let mut chars = s.chars();
    let first = chars.next()?;
    if !first.is_ascii_uppercase() {
        return None;
    }
    let mut split_at = first.len_utf8();
    if let Some(second) = chars.next() {
        if second.is_ascii_lowercase() && s.len() > split_at + second.len_utf8() {
            // Only merge 2-letter elements like Cl/Br/Si/Sn/Se/Te when clearly a symbol.
            let two = &s[..split_at + second.len_utf8()];
            if matches!(
                two,
                "Cl" | "Br"
                    | "Si"
                    | "Sn"
                    | "Se"
                    | "Te"
                    | "Ge"
                    | "As"
                    | "Li"
                    | "Na"
                    | "Mg"
                    | "Pd"
                    | "Pt"
                    | "Fe"
                    | "Cu"
                    | "Zn"
                    | "Al"
                    | "Ag"
                    | "Au"
                    | "Hg"
                    | "Pb"
                    | "Ru"
                    | "Rh"
                    | "Ir"
                    | "Co"
                    | "Ni"
                    | "Mn"
                    | "Cr"
                    | "Ti"
            ) {
                split_at += second.len_utf8();
            }
        }
    }
    if split_at < s.len() {
        Some((&s[..split_at], &s[split_at..]))
    } else {
        None
    }
}

fn split_trailing_element(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len < 2 {
        return None;
    }
    let last_upper = bytes[..len].iter().rposition(|b| b.is_ascii_uppercase())?;
    if last_upper == 0 {
        return None;
    }
    let tail = &s[last_upper..];
    let is_el = tail.len() == 1
        || (tail.len() == 2
            && tail.as_bytes()[1].is_ascii_lowercase()
            && matches!(
                tail,
                "Cl" | "Br"
                    | "Si"
                    | "Sn"
                    | "Se"
                    | "Te"
                    | "Ge"
                    | "As"
                    | "Li"
                    | "Na"
                    | "Mg"
                    | "Pd"
                    | "Pt"
                    | "Fe"
                    | "Cu"
                    | "Zn"
                    | "Al"
                    | "Ag"
                    | "Au"
                    | "Hg"
                    | "Pb"
                    | "Ru"
                    | "Rh"
                    | "Ir"
                    | "Co"
                    | "Ni"
                    | "Mn"
                    | "Cr"
                    | "Ti"
            ));
    if is_el {
        Some((&s[..last_upper], tail))
    } else {
        None
    }
}

/// Peel the attachment element symbol (e.g., `O` from `OMe` or `MeO`, `N` from `NHBoc` or `BocHN`)
/// into its own `LabelToken` so the renderer anchors the atom position directly on the bonding
/// atom instead of centering the whole multi-character group string.
/// Only splits when the leading/trailing element matches `anchor_el` and the text has no spaces.
fn split_anchor_token(
    tokens: Vec<LabelToken>,
    anchor_el: &str,
    rtl: bool,
) -> (Vec<LabelToken>, usize) {
    if tokens.is_empty() || anchor_el.is_empty() {
        return (tokens, 0);
    }
    let mut out = Vec::with_capacity(tokens.len() + 1);
    if !rtl {
        if let Some(first) = tokens.first() {
            if first.script == ScriptKind::Normal
                && !first.text.chars().any(char::is_whitespace)
                && first.text.len() > anchor_el.len()
            {
                if let Some((head, rest)) = split_leading_element(&first.text) {
                    if head == anchor_el {
                        out.push(LabelToken {
                            text: head.to_string(),
                            script: ScriptKind::Normal,
                        });
                        out.push(LabelToken {
                            text: rest.to_string(),
                            script: ScriptKind::Normal,
                        });
                        out.extend(tokens.into_iter().skip(1));
                        return (out, 0);
                    }
                }
            }
        }
        (tokens, 0)
    } else {
        let last_norm = tokens
            .iter()
            .rposition(|t| t.script == ScriptKind::Normal)
            .unwrap_or(tokens.len() - 1);
        let mut anchor = last_norm;
        for (i, tok) in tokens.into_iter().enumerate() {
            if i == last_norm
                && tok.script == ScriptKind::Normal
                && !tok.text.chars().any(char::is_whitespace)
                && tok.text.len() > anchor_el.len()
            {
                if let Some((prefix, el)) = split_trailing_element(&tok.text) {
                    if el == anchor_el {
                        out.push(LabelToken {
                            text: prefix.to_string(),
                            script: ScriptKind::Normal,
                        });
                        anchor = out.len();
                        out.push(LabelToken {
                            text: el.to_string(),
                            script: ScriptKind::Normal,
                        });
                        continue;
                    }
                }
            }
            out.push(tok);
        }
        (out, anchor)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layout_atom_label(
    element: &str,
    custom_text: Option<&str>,
    charge: i8,
    radical: u8,
    isotope: Option<u16>,
    explicit_h: Option<u8>,
    show_carbon: bool,
    bond_order_sum: f64,
    bond_dirs_mol: &[[f64; 2]],
    style: &DocumentStyle,
) -> Option<FormattedAtomLabel> {
    if let Some(custom) = custom_text {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let dir = pick_direction(element, bond_dirs_mol);
            let rtl = matches!(dir, LabelDirection::RightToLeft);
            let oriented = if rtl {
                reverse_condensed_group(trimmed)
            } else {
                trimmed.to_string()
            };
            let mut raw_tokens = tokenize_chemical_formula(&oriented);
            if let Some(c_txt) = format_charge_text(charge) {
                if !oriented.ends_with('+') && !oriented.ends_with('-') && !oriented.ends_with('−')
                {
                    push_token(&mut raw_tokens, ScriptKind::Superscript, &c_txt);
                }
            }
            let anchor_el = normalize_symbol(element);
            let (tokens, anchor_idx) = split_anchor_token(raw_tokens, &anchor_el, rtl);
            let plain: String = tokens.iter().map(|t| t.text.as_str()).collect();
            let (min_x, max_x, min_y, max_y) =
                compute_label_bounds(&tokens, anchor_idx, dir, style);
            return Some(FormattedAtomLabel {
                direction: dir,
                plain,
                tokens,
                anchor_token_index: anchor_idx,
                min_x_pt: min_x,
                max_x_pt: max_x,
                min_y_pt: min_y,
                max_y_pt: max_y,
            });
        }
    }

    let sym = normalize_symbol(element);
    let is_carbon = sym.is_empty() || sym == "C";
    if is_carbon
        && !show_carbon
        && charge == 0
        && radical == 0
        && isotope.is_none()
        && explicit_h.is_none()
        && !bond_dirs_mol.is_empty()
    {
        return None;
    }

    let el_display = if is_carbon { "C" } else { sym.as_str() };
    let h_count = explicit_h
        .unwrap_or_else(|| implicit_hydrogens(el_display, charge, bond_order_sum, radical));

    let dir = pick_direction(el_display, bond_dirs_mol);
    let mut tokens: Vec<LabelToken> = Vec::new();
    // Per Spec 26 §3.1: StackedAbove places the H token first, then the element.
    let h_before = matches!(
        dir,
        LabelDirection::RightToLeft | LabelDirection::StackedAbove
    ) || (bond_dirs_mol.is_empty() && is_h_first_element(el_display));

    if let Some(iso) = isotope {
        tokens.push(LabelToken {
            text: iso.to_string(),
            script: ScriptKind::Superscript,
        });
    }

    let anchor_token_index;
    if h_count > 0 && h_before {
        tokens.push(LabelToken {
            text: "H".to_string(),
            script: ScriptKind::Normal,
        });
        if h_count > 1 {
            tokens.push(LabelToken {
                text: h_count.to_string(),
                script: ScriptKind::Subscript,
            });
        }
        anchor_token_index = tokens.len();
        tokens.push(LabelToken {
            text: el_display.to_string(),
            script: ScriptKind::Normal,
        });
    } else {
        anchor_token_index = tokens.len();
        tokens.push(LabelToken {
            text: el_display.to_string(),
            script: ScriptKind::Normal,
        });
        if h_count > 0 {
            tokens.push(LabelToken {
                text: "H".to_string(),
                script: ScriptKind::Normal,
            });
            if h_count > 1 {
                tokens.push(LabelToken {
                    text: h_count.to_string(),
                    script: ScriptKind::Subscript,
                });
            }
        }
    }

    if let Some(c_txt) = format_charge_text(charge) {
        tokens.push(LabelToken {
            text: c_txt,
            script: ScriptKind::Superscript,
        });
    }
    if radical == 1 {
        tokens.push(LabelToken {
            text: "•".to_string(),
            script: ScriptKind::Superscript,
        });
    } else if radical >= 2 {
        tokens.push(LabelToken {
            text: ":".to_string(),
            script: ScriptKind::Superscript,
        });
    }

    let plain: String = tokens.iter().map(|t| t.text.as_str()).collect();
    let (min_x, max_x, min_y, max_y) =
        compute_label_bounds(&tokens, anchor_token_index, dir, style);

    Some(FormattedAtomLabel {
        direction: dir,
        plain,
        tokens,
        anchor_token_index,
        min_x_pt: min_x,
        max_x_pt: max_x,
        min_y_pt: min_y,
        max_y_pt: max_y,
    })
}

fn compute_label_bounds(
    tokens: &[LabelToken],
    anchor_idx: usize,
    dir: LabelDirection,
    style: &DocumentStyle,
) -> (f64, f64, f64, f64) {
    let widths: Vec<f64> = tokens.iter().map(|t| token_advance_pt(t, style)).collect();
    let half_cap = 0.5 * style.cap_height_pt();
    let is_stacked = matches!(
        dir,
        LabelDirection::StackedAbove | LabelDirection::StackedBelow
    ) && tokens.len() >= 2
        && tokens.iter().any(|t| t.text == "H");

    if is_stacked {
        // Vertical stacking: anchor element centered at (0, 0), H-group directly above/below.
        let anchor_w = widths.get(anchor_idx).copied().unwrap_or(0.0);
        let h_w: f64 = widths
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != anchor_idx && tokens[i].script != ScriptKind::Superscript)
            .map(|(_, &w)| w)
            .sum();
        let max_hw = 0.5 * anchor_w.max(h_w);
        let pitch = style.stacked_pitch_pt();
        let (min_y, max_y) = if matches!(dir, LabelDirection::StackedAbove) {
            (-half_cap - pitch, half_cap)
        } else {
            (-half_cap, half_cap + pitch)
        };
        return (-max_hw, max_hw, min_y, max_y);
    }

    let total_w: f64 = widths.iter().sum();
    let (min_x, max_x) = if matches!(dir, LabelDirection::Centered) || tokens.len() <= 1 {
        (-0.5 * total_w, 0.5 * total_w)
    } else {
        let before: f64 = widths.iter().take(anchor_idx).sum();
        let anchor_w = widths.get(anchor_idx).copied().unwrap_or(0.0);
        let min_x = -before - 0.5 * anchor_w;
        (min_x, min_x + total_w)
    };

    let has_sub = tokens.iter().any(|t| t.script == ScriptKind::Subscript);
    let has_sup = tokens.iter().any(|t| t.script == ScriptKind::Superscript);
    let min_y = if has_sup {
        -half_cap - style.superscript_rise_pt() * 0.55
    } else {
        -half_cap
    };
    let max_y = if has_sub {
        half_cap + style.subscript_drop_pt() * 0.85
    } else {
        half_cap
    };
    (min_x, max_x, min_y, max_y)
}
