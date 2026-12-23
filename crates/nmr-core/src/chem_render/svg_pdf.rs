//! Vector scene compiler and SVG 1.1 / PDF 1.4 / PNG / PPM exporters.
//!
//! # Provenance
//! Original clean-room Rust implementation conforming to open specifications:
//! - W3C Scalable Vector Graphics (SVG) 1.1 (Second Edition)
//! - ISO 32000-1:2008 (PDF 1.4 content streams, Base-14 Type1 fonts with
//!   WinAnsi/Symbol encodings, `ExtGState` transparency, `xref` table)
//! - ISO/IEC 15948:2004 (PNG chunk format, IEEE 802.3 CRC-32, zlib/DEFLATE via `flate2`)
//! - Netpbm binary PPM (`P6`) specification
//! - Standard binomial (Pascal) multiplet convolution for first-order 1D NMR multiplets
//! - Spec 26 (`docs/specs/26-clean-room-2d-chem-engine.md`)

use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::io::Write;

use super::styles::{
    char_advance_em, layout_atom_label, text_advance_pt, DocumentStyle, FormattedAtomLabel,
    LabelDirection, RgbaColor, ScriptKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BondOrder {
    #[default]
    Single,
    Double,
    Triple,
    Aromatic,
    Quadruple,
    HydrogenBond,
}

impl BondOrder {
    pub fn valence_order(self) -> f64 {
        match self {
            BondOrder::Single => 1.0,
            BondOrder::Double => 2.0,
            BondOrder::Triple => 3.0,
            BondOrder::Aromatic => 1.5,
            BondOrder::Quadruple => 4.0,
            BondOrder::HydrogenBond => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BondStereo {
    #[default]
    None,
    UpWedge,
    DownHash,
    UpHollow,
    Wavy,
    Dative,
    Bold,
    Dashed,
    CrossedDouble,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DoubleBondSide {
    #[default]
    Auto,
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneAtom {
    pub label: String,
    pub text: Option<String>,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub charge: i8,
    pub radical: u8,
    pub isotope: Option<u16>,
    pub explicit_h: Option<u8>,
    pub show_carbon: bool,
    pub cip_label: Option<String>,
    pub lone_pairs: u8,
    pub color: Option<RgbaColor>,
    pub highlight: Option<RgbaColor>,
    pub multi_center_atoms: Vec<usize>,
}

impl SceneAtom {
    pub fn new(label: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            label: label.into(),
            text: None,
            x,
            y,
            z: 0.0,
            charge: 0,
            radical: 0,
            isotope: None,
            explicit_h: None,
            show_carbon: false,
            cip_label: None,
            lone_pairs: 0,
            color: None,
            highlight: None,
            multi_center_atoms: Vec::new(),
        }
    }

    pub fn carbon(x: f64, y: f64) -> Self {
        Self::new("C", x, y)
    }

    pub fn with_group(
        label: impl Into<String>,
        group_text: impl Into<String>,
        x: f64,
        y: f64,
    ) -> Self {
        let mut a = Self::new(label, x, y);
        a.text = Some(group_text.into());
        a
    }

    pub fn is_multi_center(&self) -> bool {
        !self.multi_center_atoms.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneBond {
    pub a: usize,
    pub b: usize,
    pub order: BondOrder,
    pub stereo: BondStereo,
    pub side: DoubleBondSide,
    pub ez_label: Option<String>,
    pub color: Option<RgbaColor>,
    pub highlight: Option<RgbaColor>,
}

impl SceneBond {
    pub fn new(a: usize, b: usize, order: BondOrder) -> Self {
        Self {
            a,
            b,
            order,
            stereo: BondStereo::None,
            side: DoubleBondSide::Auto,
            ez_label: None,
            color: None,
            highlight: None,
        }
    }

    pub fn single(a: usize, b: usize) -> Self {
        Self::new(a, b, BondOrder::Single)
    }

    pub fn double(a: usize, b: usize) -> Self {
        Self::new(a, b, BondOrder::Double)
    }

    pub fn triple(a: usize, b: usize) -> Self {
        Self::new(a, b, BondOrder::Triple)
    }

    pub fn aromatic(a: usize, b: usize) -> Self {
        Self::new(a, b, BondOrder::Aromatic)
    }

    pub fn wedge(a: usize, b: usize) -> Self {
        let mut bnd = Self::single(a, b);
        bnd.stereo = BondStereo::UpWedge;
        bnd
    }

    pub fn hash(a: usize, b: usize) -> Self {
        let mut bnd = Self::single(a, b);
        bnd.stereo = BondStereo::DownHash;
        bnd
    }

    pub fn wavy(a: usize, b: usize) -> Self {
        let mut bnd = Self::single(a, b);
        bnd.stereo = BondStereo::Wavy;
        bnd
    }

    pub fn dative(a: usize, b: usize) -> Self {
        let mut bnd = Self::single(a, b);
        bnd.stereo = BondStereo::Dative;
        bnd
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArrowKind {
    Solid,
    Equilibrium,
    UnbalancedEquilibrium,
    Resonance,
    Retrosynthetic,
    NoGo,
    Dashed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneReactionArrow {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub kind: ArrowKind,
    pub above_text: Option<String>,
    pub below_text: Option<String>,
    pub color: Option<RgbaColor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PushingArrowKind {
    FullTwoElectron,
    FishhookOneElectron,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneCurvedArrow {
    pub start: [f64; 2],
    pub ctrl1: [f64; 2],
    pub ctrl2: [f64; 2],
    pub end: [f64; 2],
    pub kind: PushingArrowKind,
    pub fishhook_left: bool,
    pub dashed: bool,
    pub color: Option<RgbaColor>,
}

impl SceneCurvedArrow {
    pub fn from_chord(
        start: [f64; 2],
        end: [f64; 2],
        bow_mol: f64,
        kind: PushingArrowKind,
    ) -> Self {
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-9);
        let nx = -dy / len;
        let ny = dx / len;
        Self {
            start,
            ctrl1: [
                start[0] + 0.30 * dx + bow_mol * nx,
                start[1] + 0.30 * dy + bow_mol * ny,
            ],
            ctrl2: [
                start[0] + 0.70 * dx + bow_mol * nx,
                start[1] + 0.70 * dy + bow_mol * ny,
            ],
            end,
            kind,
            fishhook_left: false,
            dashed: false,
            color: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BracketStyle {
    Square,
    Parenthesis,
    CurlyBrace,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneBracket {
    pub min: [f64; 2],
    pub max: [f64; 2],
    pub style: BracketStyle,
    pub subscript: Option<String>,
    pub superscript: Option<String>,
    pub color: Option<RgbaColor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrbitalType {
    S,
    P,
    DClover,
    Dz2,
    HybridSp3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrbitalShading {
    ShadedAndOpen,
    DualPhaseColored,
    OutlineOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneOrbital {
    pub center: [f64; 2],
    pub size_mol: f64,
    pub angle_deg: f64,
    pub orbital_type: OrbitalType,
    pub shading: OrbitalShading,
    pub color: Option<RgbaColor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TlcSpotStyle {
    Solid,
    Hollow,
    UvActive,
    Faint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcSpot {
    pub lane: usize,
    pub rf: f64,
    pub radius_mol: f64,
    pub tailing: f64,
    pub style: TlcSpotStyle,
    pub label: Option<String>,
    pub color: Option<RgbaColor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneTlcPlate {
    pub origin: [f64; 2],
    pub width_mol: f64,
    pub height_mol: f64,
    pub lane_labels: Vec<String>,
    pub baseline_frac: f64,
    pub solvent_front_frac: f64,
    pub show_rf_scale: bool,
    pub spots: Vec<TlcSpot>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectrumSignal1D {
    pub ppm: f64,
    pub multiplicity: String,
    pub couplings_hz: Vec<f64>,
    pub integral: f64,
    pub atom_indices: Vec<usize>,
    pub assignment_label: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneSpectrum1D {
    pub origin: [f64; 2],
    pub width_mol: f64,
    pub height_mol: f64,
    pub nucleus: String,
    pub spectrometer_mhz: f64,
    pub ppm_min: f64,
    pub ppm_max: f64,
    pub linewidth_hz: f64,
    pub show_integrals: bool,
    pub show_peak_labels: bool,
    pub title: Option<String>,
    pub signals: Vec<SpectrumSignal1D>,
    pub custom_trace: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneText {
    pub pos: [f64; 2],
    pub text: String,
    pub font_size_pt: Option<f64>,
    pub bold: bool,
    pub italic: bool,
    pub centered: bool,
    pub color: Option<RgbaColor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneRingFill {
    pub atoms: Vec<usize>,
    pub color: RgbaColor,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderScene {
    pub atoms: Vec<SceneAtom>,
    pub bonds: Vec<SceneBond>,
    pub ring_fills: Vec<SceneRingFill>,
    pub reaction_arrows: Vec<SceneReactionArrow>,
    pub curved_arrows: Vec<SceneCurvedArrow>,
    pub brackets: Vec<SceneBracket>,
    pub orbitals: Vec<SceneOrbital>,
    pub tlc_plates: Vec<SceneTlcPlate>,
    pub spectra_1d: Vec<SceneSpectrum1D>,
    pub texts: Vec<SceneText>,
    pub aromatic_circles: Vec<Vec<usize>>,
}

impl RenderScene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
            && self.bonds.is_empty()
            && self.ring_fills.is_empty()
            && self.reaction_arrows.is_empty()
            && self.curved_arrows.is_empty()
            && self.brackets.is_empty()
            && self.orbitals.is_empty()
            && self.tlc_plates.is_empty()
            && self.spectra_1d.is_empty()
            && self.texts.is_empty()
            && self.aromatic_circles.is_empty()
    }

    pub fn add_atom(&mut self, atom: SceneAtom) -> usize {
        let idx = self.atoms.len();
        self.atoms.push(atom);
        idx
    }

    pub fn add_bond(&mut self, bond: SceneBond) -> usize {
        let idx = self.bonds.len();
        self.bonds.push(bond);
        idx
    }

    pub fn translate(&mut self, dx: f64, dy: f64) {
        for a in &mut self.atoms {
            a.x += dx;
            a.y += dy;
        }
        for r in &mut self.reaction_arrows {
            r.from[0] += dx;
            r.from[1] += dy;
            r.to[0] += dx;
            r.to[1] += dy;
        }
        for c in &mut self.curved_arrows {
            for pt in [&mut c.start, &mut c.ctrl1, &mut c.ctrl2, &mut c.end] {
                pt[0] += dx;
                pt[1] += dy;
            }
        }
        for b in &mut self.brackets {
            b.min[0] += dx;
            b.min[1] += dy;
            b.max[0] += dx;
            b.max[1] += dy;
        }
        for o in &mut self.orbitals {
            o.center[0] += dx;
            o.center[1] += dy;
        }
        for p in &mut self.tlc_plates {
            p.origin[0] += dx;
            p.origin[1] += dy;
        }
        for s in &mut self.spectra_1d {
            s.origin[0] += dx;
            s.origin[1] += dy;
        }
        for t in &mut self.texts {
            t.pos[0] += dx;
            t.pos[1] += dy;
        }
    }

    pub fn merge_at(&mut self, other: &RenderScene, offset_x: f64, offset_y: f64) -> usize {
        let base = self.atoms.len();
        for a in &other.atoms {
            let mut na = a.clone();
            na.x += offset_x;
            na.y += offset_y;
            na.multi_center_atoms = na
                .multi_center_atoms
                .into_iter()
                .map(|i| i + base)
                .collect();
            self.atoms.push(na);
        }
        for b in &other.bonds {
            let mut nb = b.clone();
            nb.a += base;
            nb.b += base;
            self.bonds.push(nb);
        }
        for rf in &other.ring_fills {
            self.ring_fills.push(SceneRingFill {
                atoms: rf.atoms.iter().map(|i| i + base).collect(),
                color: rf.color,
            });
        }
        for ac in &other.aromatic_circles {
            self.aromatic_circles
                .push(ac.iter().map(|i| i + base).collect());
        }
        for r in &other.reaction_arrows {
            let mut nr = r.clone();
            nr.from[0] += offset_x;
            nr.from[1] += offset_y;
            nr.to[0] += offset_x;
            nr.to[1] += offset_y;
            self.reaction_arrows.push(nr);
        }
        for c in &other.curved_arrows {
            let mut nc = c.clone();
            for pt in [&mut nc.start, &mut nc.ctrl1, &mut nc.ctrl2, &mut nc.end] {
                pt[0] += offset_x;
                pt[1] += offset_y;
            }
            self.curved_arrows.push(nc);
        }
        for b in &other.brackets {
            let mut nb = b.clone();
            nb.min[0] += offset_x;
            nb.min[1] += offset_y;
            nb.max[0] += offset_x;
            nb.max[1] += offset_y;
            self.brackets.push(nb);
        }
        for o in &other.orbitals {
            let mut no = o.clone();
            no.center[0] += offset_x;
            no.center[1] += offset_y;
            self.orbitals.push(no);
        }
        for p in &other.tlc_plates {
            let mut np = p.clone();
            np.origin[0] += offset_x;
            np.origin[1] += offset_y;
            self.tlc_plates.push(np);
        }
        for s in &other.spectra_1d {
            let mut ns = s.clone();
            ns.origin[0] += offset_x;
            ns.origin[1] += offset_y;
            for sig in &mut ns.signals {
                sig.atom_indices = sig.atom_indices.iter().map(|i| i + base).collect();
            }
            self.spectra_1d.push(ns);
        }
        for t in &other.texts {
            let mut nt = t.clone();
            nt.pos[0] += offset_x;
            nt.pos[1] += offset_y;
            self.texts.push(nt);
        }
        base
    }

    pub fn atom_centroid(&self) -> [f64; 2] {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut n = 0usize;
        for a in &self.atoms {
            if a.x.is_finite() && a.y.is_finite() {
                sx += a.x;
                sy += a.y;
                n += 1;
            }
        }
        if n == 0 {
            [0.0, 0.0]
        } else {
            let inv = 1.0 / n as f64;
            [sx * inv, sy * inv]
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PathCmd {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    CubicTo(f64, f64, f64, f64, f64, f64),
    Close,
}

#[derive(Debug, Clone, PartialEq)]
pub enum VectorPrimitive {
    Line {
        p1: [f64; 2],
        p2: [f64; 2],
        width_pt: f64,
        color: RgbaColor,
        dash_pt: Option<[f64; 2]>,
    },
    Polygon {
        points: Vec<[f64; 2]>,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
    },
    Path {
        cmds: Vec<PathCmd>,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
        dash_pt: Option<[f64; 2]>,
    },
    Circle {
        center: [f64; 2],
        radius_pt: f64,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
        dash_pt: Option<[f64; 2]>,
    },
    Text {
        pos: [f64; 2],
        text: String,
        font_size_pt: f64,
        bold: bool,
        italic: bool,
        color: RgbaColor,
    },
}

#[derive(Debug, Clone)]
pub struct CompiledScene {
    pub width_pt: f64,
    pub height_pt: f64,
    pub shift_x_pt: f64,
    pub shift_y_pt: f64,
    pub atom_labels: Vec<Option<FormattedAtomLabel>>,
    pub primitives: Vec<VectorPrimitive>,
}

fn pt_finite(p: [f64; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

fn canonical_cycle(cycle: &[usize]) -> Vec<usize> {
    if cycle.is_empty() {
        return Vec::new();
    }
    let n = cycle.len();
    let mut best = cycle.to_vec();
    for start in 0..n {
        let mut fwd = Vec::with_capacity(n);
        let mut rev = Vec::with_capacity(n);
        for k in 0..n {
            fwd.push(cycle[(start + k) % n]);
            rev.push(cycle[(start + n - k) % n]);
        }
        if fwd < best {
            best = fwd;
        }
        if rev < best {
            best = rev;
        }
    }
    best
}

pub fn perceive_small_rings(atoms_len: usize, bonds: &[SceneBond]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); atoms_len];
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for b in bonds {
        if b.order == BondOrder::HydrogenBond || b.a == b.b || b.a >= atoms_len || b.b >= atoms_len
        {
            continue;
        }
        let e = if b.a < b.b { (b.a, b.b) } else { (b.b, b.a) };
        if !edges.contains(&e) {
            edges.push(e);
            adj[e.0].push(e.1);
            adj[e.1].push(e.0);
        }
    }

    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut rings: Vec<Vec<usize>> = Vec::new();

    for &(u, v) in &edges {
        if adj[u].len() < 2 || adj[v].len() < 2 {
            continue;
        }
        let mut dist = vec![usize::MAX; atoms_len];
        let mut prev = vec![usize::MAX; atoms_len];
        let mut queue = VecDeque::new();
        dist[u] = 0;
        queue.push_back(u);

        while let Some(curr) = queue.pop_front() {
            if curr == v {
                break;
            }
            if dist[curr] >= 7 {
                continue;
            }
            for &nxt in &adj[curr] {
                if (curr == u && nxt == v) || (curr == v && nxt == u) {
                    continue;
                }
                if dist[nxt] == usize::MAX {
                    dist[nxt] = dist[curr] + 1;
                    prev[nxt] = curr;
                    queue.push_back(nxt);
                }
            }
        }

        if dist[v] != usize::MAX && dist[v] >= 2 && dist[v] <= 7 {
            let mut path = Vec::new();
            let mut node = v;
            while node != usize::MAX {
                path.push(node);
                if node == u {
                    break;
                }
                node = prev[node];
            }
            let canon = canonical_cycle(&path);
            if seen.insert(canon.clone()) {
                rings.push(canon);
            }
        }
    }

    rings.sort_by_key(|r| r.len());
    rings
}

fn binom_coeff(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut res = 1.0;
    for i in 0..k {
        res *= (n - i) as f64 / (i + 1) as f64;
    }
    res
}

fn parse_multiplet_orders(multiplicity: &str, couplings_len: usize) -> Vec<usize> {
    let raw = multiplicity.trim().to_ascii_lowercase();
    let cleaned = raw
        .strip_prefix("br.")
        .or_else(|| raw.strip_prefix("br "))
        .or_else(|| raw.strip_prefix("broad "))
        .unwrap_or(&raw)
        .trim();

    // Non-first-order spin systems (e.g., AB quartet) must NOT expand as Pascal 1:3:3:1.
    if cleaned.contains("ab") || cleaned == "aa'bb'" || cleaned == "a2b2" || cleaned == "abc" {
        return vec![];
    }
    if cleaned.is_empty() || cleaned == "m" || cleaned == "multiplet" {
        return vec![2; couplings_len];
    }
    if matches!(cleaned, "s" | "brs" | "singlet") {
        return vec![];
    }
    match cleaned {
        "d" | "doublet" => return vec![2],
        "t" | "triplet" => return vec![3],
        "q" | "quart" | "quartet" => return vec![4],
        "p" | "quint" | "quintet" | "pent" | "pentet" => return vec![5],
        "sex" | "sext" | "sextet" => return vec![6],
        "sept" | "septet" | "hept" | "heptet" => return vec![7],
        "oct" | "octet" => return vec![8],
        "non" | "nonet" => return vec![9],
        _ => {}
    }

    let mut orders = Vec::new();
    let mut rest = cleaned;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("sept") {
            orders.push(7);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sext") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sex") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("quint") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("pent") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("oct") {
            orders.push(8);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("non") {
            orders.push(9);
            rest = r;
        } else {
            let mut chars = rest.chars();
            let ch = chars.next().unwrap();
            rest = chars.as_str();
            match ch {
                'd' => orders.push(2),
                't' => orders.push(3),
                'q' => orders.push(4),
                'p' => orders.push(5),
                _ => {}
            }
        }
    }
    orders
}

pub fn expand_multiplet_lines_hz(multiplicity: &str, couplings_hz: &[f64]) -> Vec<(f64, f64)> {
    let raw_lower = multiplicity.trim().to_ascii_lowercase();
    if raw_lower.contains("ab") {
        // Non-first-order AB quartet: emit the two split lines at ±J/2 when a coupling J is given
        // instead of collapsing to a single line or expanding as a Pascal 1:3:3:1 quartet.
        let j_raw = couplings_hz.first().copied().unwrap_or(0.0);
        let j = if j_raw.is_finite() { j_raw.abs() } else { 0.0 };
        if j > 1e-9 {
            return vec![(-0.5 * j, 0.5), (0.5 * j, 0.5)];
        }
        return vec![(0.0, 1.0)];
    }
    let orders = parse_multiplet_orders(multiplicity, couplings_hz.len());
    let mut lines: Vec<(f64, f64)> = vec![(0.0, 1.0)];

    for (idx, order) in orders.into_iter().enumerate() {
        if order <= 1 {
            continue;
        }
        let j_raw = couplings_hz.get(idx).copied().unwrap_or(0.0);
        let j = if j_raw.is_finite() { j_raw.abs() } else { 0.0 };
        let n = order - 1;
        let denom = (1u64 << n.min(62)) as f64;
        let mut next: Vec<(f64, f64)> = Vec::with_capacity(lines.len() * order);
        for &(offset, amp) in &lines {
            for k in 0..order {
                let weight = binom_coeff(n, k) / denom;
                let shift = (k as f64 - 0.5 * n as f64) * j;
                next.push((offset + shift, amp * weight));
            }
        }
        lines = coalesce_lines(next);
    }

    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    lines
}

fn coalesce_lines(mut raw: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (pos, amp) in raw {
        if !pos.is_finite() || !amp.is_finite() {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if (pos - last.0).abs() < 1e-6 {
                let total = last.1 + amp;
                if total > 0.0 {
                    last.0 = (last.0 * last.1 + pos * amp) / total;
                }
                last.1 = total;
                continue;
            }
        }
        out.push((pos, amp));
    }
    out
}

fn effective_atom_pos_mol(scene: &RenderScene, idx: usize) -> [f64; 2] {
    let a = &scene.atoms[idx];
    if a.multi_center_atoms.is_empty() {
        return [a.x, a.y];
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut count = 0usize;
    for &m in &a.multi_center_atoms {
        if let Some(ma) = scene.atoms.get(m) {
            if ma.x.is_finite() && ma.y.is_finite() {
                sx += ma.x;
                sy += ma.y;
                count += 1;
            }
        }
    }
    if count > 0 {
        [sx / count as f64, sy / count as f64]
    } else {
        [a.x, a.y]
    }
}

fn mol_to_pt(p: [f64; 2], scale: f64) -> [f64; 2] {
    [p[0] * scale, -p[1] * scale]
}

fn clip_ray_against_box(origin: [f64; 2], dir: [f64; 2], box_pt: [f64; 4]) -> f64 {
    let [min_x, min_y, max_x, max_y] = box_pt;
    let mut t_exit = f64::INFINITY;
    if dir[0].abs() > 1e-9 {
        let tx = if dir[0] > 0.0 {
            (max_x - origin[0]) / dir[0]
        } else {
            (min_x - origin[0]) / dir[0]
        };
        if tx >= 0.0 {
            t_exit = t_exit.min(tx);
        }
    }
    if dir[1].abs() > 1e-9 {
        let ty = if dir[1] > 0.0 {
            (max_y - origin[1]) / dir[1]
        } else {
            (min_y - origin[1]) / dir[1]
        };
        if ty >= 0.0 {
            t_exit = t_exit.min(ty);
        }
    }
    if t_exit.is_finite() {
        t_exit
    } else {
        0.0
    }
}

fn clip_bond_endpoints(
    p1: [f64; 2],
    p2: [f64; 2],
    label_a: Option<&FormattedAtomLabel>,
    label_b: Option<&FormattedAtomLabel>,
    style: &DocumentStyle,
) -> ([f64; 2], [f64; 2]) {
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() || len < 1e-6 {
        return (p1, p2);
    }
    let u = [dx / len, dy / len];
    let t_a = label_a
        .map(|l| clip_ray_against_box([0.0, 0.0], u, l.clearance_box_pt(style)))
        .unwrap_or(0.0);
    let t_b = label_b
        .map(|l| clip_ray_against_box([0.0, 0.0], [-u[0], -u[1]], l.clearance_box_pt(style)))
        .unwrap_or(0.0);
    let max_trim = 0.65 * len;
    let ta = t_a.min(max_trim);
    let tb = t_b.min(max_trim);
    (
        [p1[0] + u[0] * ta, p1[1] + u[1] * ta],
        [p2[0] - u[0] * tb, p2[1] - u[1] * tb],
    )
}

fn ring_side_for_bond(
    a: usize,
    b: usize,
    pts: &[[f64; 2]],
    rings: &[Vec<usize>],
) -> Option<(f64, usize)> {
    let pa = pts[a];
    let pb = pts[b];
    if !pt_finite(pa) || !pt_finite(pb) {
        return None;
    }
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let nx = -dy;
    let ny = dx;

    let mut best_side: Option<(f64, usize)> = None;
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        let mut contains = false;
        for i in 0..ring.len() {
            let u = ring[i];
            let v = ring[(i + 1) % ring.len()];
            if (u == a && v == b) || (u == b && v == a) {
                contains = true;
                break;
            }
        }
        if !contains {
            continue;
        }
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut valid = 0usize;
        for &idx in ring {
            if let Some(&p) = pts.get(idx) {
                if pt_finite(p) {
                    cx += p[0];
                    cy += p[1];
                    valid += 1;
                }
            }
        }
        if valid < 3 {
            continue;
        }
        cx /= valid as f64;
        cy /= valid as f64;
        let mid_x = 0.5 * (pa[0] + pb[0]);
        let mid_y = 0.5 * (pa[1] + pb[1]);
        let dot = (cx - mid_x) * nx + (cy - mid_y) * ny;
        let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
        match best_side {
            None => best_side = Some((sign, ring.len())),
            Some((_, prev_len)) if ring.len() < prev_len => {
                best_side = Some((sign, ring.len()));
            }
            _ => {}
        }
    }
    best_side
}

fn is_primitive_finite(prim: &VectorPrimitive) -> bool {
    match prim {
        VectorPrimitive::Line {
            p1, p2, width_pt, ..
        } => pt_finite(*p1) && pt_finite(*p2) && width_pt.is_finite(),
        VectorPrimitive::Polygon { points, .. } => {
            !points.is_empty() && points.iter().all(|&p| pt_finite(p))
        }
        VectorPrimitive::Path { cmds, .. } => cmds.iter().all(|c| match *c {
            PathCmd::MoveTo(x, y) | PathCmd::LineTo(x, y) => x.is_finite() && y.is_finite(),
            PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite()
                    && x3.is_finite()
                    && y3.is_finite()
            }
            PathCmd::Close => true,
        }),
        VectorPrimitive::Circle {
            center, radius_pt, ..
        } => pt_finite(*center) && radius_pt.is_finite() && *radius_pt >= 0.0,
        VectorPrimitive::Text {
            pos, font_size_pt, ..
        } => pt_finite(*pos) && font_size_pt.is_finite() && *font_size_pt > 0.0,
    }
}

pub fn compile_scene_primitives(scene: &RenderScene, style: &DocumentStyle) -> CompiledScene {
    let scale = if style.bond_length_pt.is_finite() {
        style.bond_length_pt.max(1e-3)
    } else {
        14.4
    };
    let mut primitives: Vec<VectorPrimitive> = Vec::new();

    let pts_mol: Vec<[f64; 2]> = (0..scene.atoms.len())
        .map(|i| effective_atom_pos_mol(scene, i))
        .collect();
    let pts_pt: Vec<[f64; 2]> = pts_mol.iter().map(|&p| mol_to_pt(p, scale)).collect();

    let mut bond_order_sum = vec![0.0f64; scene.atoms.len()];
    let mut bond_dirs_mol: Vec<Vec<[f64; 2]>> = vec![Vec::new(); scene.atoms.len()];
    for b in &scene.bonds {
        if b.a >= scene.atoms.len() || b.b >= scene.atoms.len() {
            continue;
        }
        let vo = b.order.valence_order();
        bond_order_sum[b.a] += vo;
        bond_order_sum[b.b] += vo;
        if pt_finite(pts_mol[b.a]) && pt_finite(pts_mol[b.b]) {
            let dx = pts_mol[b.b][0] - pts_mol[b.a][0];
            let dy = pts_mol[b.b][1] - pts_mol[b.a][1];
            bond_dirs_mol[b.a].push([dx, dy]);
            bond_dirs_mol[b.b].push([-dx, -dy]);
        }
    }

    let atom_labels: Vec<Option<FormattedAtomLabel>> = scene
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if a.is_multi_center() || !pt_finite(pts_pt[i]) {
                return None;
            }
            layout_atom_label(
                &a.label,
                a.text.as_deref(),
                a.charge,
                a.radical,
                a.isotope,
                a.explicit_h,
                a.show_carbon,
                bond_order_sum[i],
                &bond_dirs_mol[i],
                style,
            )
        })
        .collect();

    let rings = perceive_small_rings(scene.atoms.len(), &scene.bonds);

    // 1. Ring fills
    for rf in &scene.ring_fills {
        let poly: Vec<[f64; 2]> = rf
            .atoms
            .iter()
            .filter_map(|&idx| pts_pt.get(idx).copied().filter(|&p| pt_finite(p)))
            .collect();
        if poly.len() >= 3 {
            primitives.push(VectorPrimitive::Polygon {
                points: poly,
                fill: Some(rf.color),
                stroke: None,
            });
        }
    }

    // 2. Highlights behind bonds and atoms
    for b in &scene.bonds {
        if let Some(hl) = b.highlight {
            if b.a < pts_pt.len()
                && b.b < pts_pt.len()
                && pt_finite(pts_pt[b.a])
                && pt_finite(pts_pt[b.b])
            {
                primitives.push(VectorPrimitive::Line {
                    p1: pts_pt[b.a],
                    p2: pts_pt[b.b],
                    width_pt: style.bold_width_pt * 3.0,
                    color: hl,
                    dash_pt: None,
                });
            }
        }
    }
    for (i, a) in scene.atoms.iter().enumerate() {
        if let Some(hl) = a.highlight {
            if pt_finite(pts_pt[i]) {
                let r = style.atom_label_size_pt * 0.65;
                primitives.push(VectorPrimitive::Circle {
                    center: pts_pt[i],
                    radius_pt: r,
                    fill: Some(hl),
                    stroke: None,
                    dash_pt: None,
                });
            }
        }
    }

    // 3. Aromatic circles
    for ac in &scene.aromatic_circles {
        if ac.len() >= 3 {
            let mut cx = 0.0;
            let mut cy = 0.0;
            let mut valid = 0usize;
            for &idx in ac {
                if let Some(&p) = pts_pt.get(idx) {
                    if pt_finite(p) {
                        cx += p[0];
                        cy += p[1];
                        valid += 1;
                    }
                }
            }
            if valid >= 3 {
                cx /= valid as f64;
                cy /= valid as f64;
                let mut avg_r = 0.0;
                for &idx in ac {
                    if let Some(&p) = pts_pt.get(idx) {
                        if pt_finite(p) {
                            let dx = p[0] - cx;
                            let dy = p[1] - cy;
                            avg_r += (dx * dx + dy * dy).sqrt();
                        }
                    }
                }
                avg_r = (avg_r / valid as f64) * 0.60;
                primitives.push(VectorPrimitive::Circle {
                    center: [cx, cy],
                    radius_pt: avg_r,
                    fill: None,
                    stroke: Some((style.line_width_pt, style.foreground)),
                    dash_pt: None,
                });
            }
        }
    }

    // 4. Bonds
    let sep = style.double_bond_spacing_pt();
    for b in &scene.bonds {
        if b.a >= scene.atoms.len() || b.b >= scene.atoms.len() {
            continue;
        }
        if !pt_finite(pts_pt[b.a]) || !pt_finite(pts_pt[b.b]) {
            continue;
        }
        let color = b.color.unwrap_or(style.foreground);
        let (p1, p2) = clip_bond_endpoints(
            pts_pt[b.a],
            pts_pt[b.b],
            atom_labels[b.a].as_ref(),
            atom_labels[b.b].as_ref(),
            style,
        );
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let len = (dx * dx + dy * dy).sqrt();
        if !len.is_finite() || len < 1e-4 {
            continue;
        }
        let u = [dx / len, dy / len];
        let n = [-u[1], u[0]];

        match b.order {
            BondOrder::Single => match b.stereo {
                BondStereo::None => {
                    primitives.push(VectorPrimitive::Line {
                        p1,
                        p2,
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                }
                BondStereo::UpWedge | BondStereo::UpHollow => {
                    let tip_h = 0.5 * style.wedge_tip_width_pt();
                    let wide_h = 0.5 * style.wedge_wide_width_pt();
                    let poly = vec![
                        [p1[0] + n[0] * tip_h, p1[1] + n[1] * tip_h],
                        [p2[0] + n[0] * wide_h, p2[1] + n[1] * wide_h],
                        [p2[0] - n[0] * wide_h, p2[1] - n[1] * wide_h],
                        [p1[0] - n[0] * tip_h, p1[1] - n[1] * tip_h],
                    ];
                    if b.stereo == BondStereo::UpWedge {
                        primitives.push(VectorPrimitive::Polygon {
                            points: poly,
                            fill: Some(color),
                            stroke: None,
                        });
                    } else {
                        primitives.push(VectorPrimitive::Polygon {
                            points: poly,
                            fill: style.background,
                            stroke: Some((style.line_width_pt, color)),
                        });
                    }
                }
                BondStereo::DownHash => {
                    let count = style.hash_count(len);
                    let tip_h = 0.5 * style.wedge_tip_width_pt();
                    let wide_h = 0.5 * style.wedge_wide_width_pt();
                    for k in 0..count {
                        let t = if count <= 1 {
                            1.0
                        } else {
                            k as f64 / (count - 1) as f64
                        };
                        let half_w = tip_h + (wide_h - tip_h) * t;
                        let cx = p1[0] + dx * t;
                        let cy = p1[1] + dy * t;
                        primitives.push(VectorPrimitive::Line {
                            p1: [cx + n[0] * half_w, cy + n[1] * half_w],
                            p2: [cx - n[0] * half_w, cy - n[1] * half_w],
                            width_pt: style.line_width_pt,
                            color,
                            dash_pt: None,
                        });
                    }
                }
                BondStereo::Wavy => {
                    let amp = style.bold_width_pt * 0.65;
                    let waves = (len / (style.hash_spacing_pt.max(1.0) * 1.4))
                        .round()
                        .clamp(4.0, 64.0) as usize;
                    let mut cmds = vec![PathCmd::MoveTo(p1[0], p1[1])];
                    for k in 1..=waves {
                        let t = k as f64 / waves as f64;
                        let s = if k == waves {
                            0.0
                        } else if k % 2 == 1 {
                            amp
                        } else {
                            -amp
                        };
                        cmds.push(PathCmd::LineTo(
                            p1[0] + dx * t + n[0] * s,
                            p1[1] + dy * t + n[1] * s,
                        ));
                    }
                    primitives.push(VectorPrimitive::Path {
                        cmds,
                        fill: None,
                        stroke: Some((style.line_width_pt, color)),
                        dash_pt: None,
                    });
                }
                BondStereo::Dative => {
                    push_arrow_line(
                        &mut primitives,
                        p1,
                        p2,
                        style.line_width_pt,
                        style.bold_width_pt * 1.8,
                        color,
                        None,
                    );
                }
                BondStereo::Bold => {
                    primitives.push(VectorPrimitive::Line {
                        p1,
                        p2,
                        width_pt: style.bold_width_pt,
                        color,
                        dash_pt: None,
                    });
                }
                BondStereo::Dashed => {
                    primitives.push(VectorPrimitive::Line {
                        p1,
                        p2,
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: Some([style.hash_spacing_pt, style.hash_spacing_pt * 0.8]),
                    });
                }
                BondStereo::CrossedDouble => {
                    let h = 0.5 * sep;
                    primitives.push(VectorPrimitive::Line {
                        p1: [p1[0] + n[0] * h, p1[1] + n[1] * h],
                        p2: [p2[0] - n[0] * h, p2[1] - n[1] * h],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                    primitives.push(VectorPrimitive::Line {
                        p1: [p1[0] - n[0] * h, p1[1] - n[1] * h],
                        p2: [p2[0] + n[0] * h, p2[1] + n[1] * h],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                }
            },
            BondOrder::Double => {
                if b.stereo == BondStereo::CrossedDouble {
                    let h = 0.5 * sep;
                    primitives.push(VectorPrimitive::Line {
                        p1: [p1[0] + n[0] * h, p1[1] + n[1] * h],
                        p2: [p2[0] - n[0] * h, p2[1] - n[1] * h],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                    primitives.push(VectorPrimitive::Line {
                        p1: [p1[0] - n[0] * h, p1[1] - n[1] * h],
                        p2: [p2[0] + n[0] * h, p2[1] + n[1] * h],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                } else {
                    let auto_ring = ring_side_for_bond(b.a, b.b, &pts_pt, &rings);
                    let side = match b.side {
                        DoubleBondSide::Left => Some((1.0, 0)),
                        DoubleBondSide::Right => Some((-1.0, 0)),
                        DoubleBondSide::Center => None,
                        DoubleBondSide::Auto => auto_ring,
                    };
                    if let Some((sign, ring_n)) = side {
                        primitives.push(VectorPrimitive::Line {
                            p1,
                            p2,
                            width_pt: style.line_width_pt,
                            color,
                            dash_pt: None,
                        });
                        let trim = if ring_n >= 3 {
                            let theta = (ring_n as f64 - 2.0) * PI / ring_n as f64;
                            style.ring_inner_trim_pt(theta).min(0.28 * len)
                        } else {
                            style.terminal_double_inset_pt.min(0.22 * len)
                        };
                        let q1 = [
                            p1[0] + u[0] * trim + n[0] * sep * sign,
                            p1[1] + u[1] * trim + n[1] * sep * sign,
                        ];
                        let q2 = [
                            p2[0] - u[0] * trim + n[0] * sep * sign,
                            p2[1] - u[1] * trim + n[1] * sep * sign,
                        ];
                        primitives.push(VectorPrimitive::Line {
                            p1: q1,
                            p2: q2,
                            width_pt: style.line_width_pt,
                            color,
                            dash_pt: None,
                        });
                    } else {
                        let h = 0.5 * sep;
                        for sign in [-1.0, 1.0] {
                            primitives.push(VectorPrimitive::Line {
                                p1: [p1[0] + n[0] * h * sign, p1[1] + n[1] * h * sign],
                                p2: [p2[0] + n[0] * h * sign, p2[1] + n[1] * h * sign],
                                width_pt: style.line_width_pt,
                                color,
                                dash_pt: None,
                            });
                        }
                    }
                }
            }
            BondOrder::Triple => {
                for mult in [-1.0, 0.0, 1.0] {
                    primitives.push(VectorPrimitive::Line {
                        p1: [p1[0] + n[0] * sep * mult, p1[1] + n[1] * sep * mult],
                        p2: [p2[0] + n[0] * sep * mult, p2[1] + n[1] * sep * mult],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                }
            }
            BondOrder::Aromatic => {
                primitives.push(VectorPrimitive::Line {
                    p1,
                    p2,
                    width_pt: style.line_width_pt,
                    color,
                    dash_pt: None,
                });
                let (sign, ring_n) =
                    ring_side_for_bond(b.a, b.b, &pts_pt, &rings).unwrap_or((1.0, 6));
                let theta = (ring_n.max(3) as f64 - 2.0) * PI / ring_n.max(3) as f64;
                let trim = style.ring_inner_trim_pt(theta).min(0.28 * len);
                primitives.push(VectorPrimitive::Line {
                    p1: [
                        p1[0] + u[0] * trim + n[0] * sep * sign,
                        p1[1] + u[1] * trim + n[1] * sep * sign,
                    ],
                    p2: [
                        p2[0] - u[0] * trim + n[0] * sep * sign,
                        p2[1] - u[1] * trim + n[1] * sep * sign,
                    ],
                    width_pt: style.line_width_pt,
                    color,
                    dash_pt: Some([style.hash_spacing_pt, style.hash_spacing_pt * 0.7]),
                });
            }
            BondOrder::Quadruple => {
                for mult in [-1.5, -0.5, 0.5, 1.5] {
                    primitives.push(VectorPrimitive::Line {
                        p1: [
                            p1[0] + n[0] * sep * 0.72 * mult,
                            p1[1] + n[1] * sep * 0.72 * mult,
                        ],
                        p2: [
                            p2[0] + n[0] * sep * 0.72 * mult,
                            p2[1] + n[1] * sep * 0.72 * mult,
                        ],
                        width_pt: style.line_width_pt,
                        color,
                        dash_pt: None,
                    });
                }
            }
            BondOrder::HydrogenBond => {
                primitives.push(VectorPrimitive::Line {
                    p1,
                    p2,
                    width_pt: (style.line_width_pt * 0.85).max(0.35),
                    color,
                    dash_pt: Some([style.hash_spacing_pt * 0.6, style.hash_spacing_pt * 0.8]),
                });
            }
        }

        if let Some(ez) = &b.ez_label {
            let mid = [
                0.5 * (p1[0] + p2[0]) + n[0] * (sep + 4.0),
                0.5 * (p1[1] + p2[1]) + n[1] * (sep + 4.0),
            ];
            primitives.push(VectorPrimitive::Text {
                pos: mid,
                text: format!("({ez})"),
                font_size_pt: style.atom_label_size_pt * 0.68,
                bold: false,
                italic: true,
                color,
            });
        }
    }

    // 5. Atom labels, lone pairs, CIP stereodescriptors
    for (i, a) in scene.atoms.iter().enumerate() {
        let p = pts_pt[i];
        if !pt_finite(p) {
            continue;
        }
        let color = style.color_for_element(&a.label, a.color);
        if let Some(lbl) = &atom_labels[i] {
            let widths: Vec<f64> = lbl
                .tokens
                .iter()
                .map(|t| {
                    let sz = match t.script {
                        ScriptKind::Normal => style.atom_label_size_pt,
                        ScriptKind::Subscript => style.subscript_size_pt(),
                        ScriptKind::Superscript => style.superscript_size_pt(),
                    };
                    text_advance_pt(&t.text, sz)
                })
                .collect();
            let is_stacked = matches!(
                lbl.direction,
                LabelDirection::StackedAbove | LabelDirection::StackedBelow
            ) && lbl.tokens.len() >= 2
                && a.text.is_none()
                && lbl.tokens.iter().any(|t| t.text == "H");
            let base_y = p[1] + 0.5 * style.cap_height_pt();
            if is_stacked {
                // Draw anchor element centered at (p[0], p[1]) and stack H-group directly above/below.
                let anchor_tok = &lbl.tokens[lbl.anchor_token_index];
                let anchor_w = widths[lbl.anchor_token_index];
                let anchor_x = p[0] - 0.5 * anchor_w;
                primitives.push(VectorPrimitive::Text {
                    pos: [anchor_x, base_y],
                    text: anchor_tok.text.clone(),
                    font_size_pt: style.atom_label_size_pt,
                    bold: style.atom_label_bold,
                    italic: false,
                    color,
                });
                let h_indices: Vec<usize> = (0..lbl.tokens.len())
                    .filter(|&k| {
                        k != lbl.anchor_token_index
                            && lbl.tokens[k].script != ScriptKind::Superscript
                    })
                    .collect();
                let h_total_w: f64 = h_indices.iter().map(|&k| widths[k]).sum();
                let mut hx = p[0] - 0.5 * h_total_w;
                let hy_base = if matches!(lbl.direction, LabelDirection::StackedAbove) {
                    base_y - style.stacked_pitch_pt()
                } else {
                    base_y + style.stacked_pitch_pt()
                };
                for k in h_indices {
                    let tok = &lbl.tokens[k];
                    let (sz, y_off) = match tok.script {
                        ScriptKind::Subscript => {
                            (style.subscript_size_pt(), style.subscript_drop_pt())
                        }
                        _ => (style.atom_label_size_pt, 0.0),
                    };
                    primitives.push(VectorPrimitive::Text {
                        pos: [hx, hy_base + y_off],
                        text: tok.text.clone(),
                        font_size_pt: sz,
                        bold: style.atom_label_bold,
                        italic: false,
                        color,
                    });
                    hx += widths[k];
                }
                // Trailing isotope/charge superscripts placed to the right of anchor element.
                let mut sx = anchor_x + anchor_w;
                for (k, tok) in lbl.tokens.iter().enumerate() {
                    if k != lbl.anchor_token_index && tok.script == ScriptKind::Superscript {
                        primitives.push(VectorPrimitive::Text {
                            pos: [sx, base_y - style.superscript_rise_pt()],
                            text: tok.text.clone(),
                            font_size_pt: style.superscript_size_pt(),
                            bold: style.atom_label_bold,
                            italic: false,
                            color,
                        });
                        sx += widths[k];
                    }
                }
            } else {
                let mut cursor_x = p[0]
                    + if matches!(lbl.direction, LabelDirection::Centered) {
                        -0.5 * widths.iter().sum::<f64>()
                    } else {
                        let before: f64 = widths.iter().take(lbl.anchor_token_index).sum();
                        let anchor_w = widths.get(lbl.anchor_token_index).copied().unwrap_or(0.0);
                        -before - 0.5 * anchor_w
                    };
                for (tok, w) in lbl.tokens.iter().zip(widths.iter()) {
                    let (sz, y_off) = match tok.script {
                        ScriptKind::Normal => (style.atom_label_size_pt, 0.0),
                        ScriptKind::Subscript => {
                            (style.subscript_size_pt(), style.subscript_drop_pt())
                        }
                        ScriptKind::Superscript => {
                            (style.superscript_size_pt(), -style.superscript_rise_pt())
                        }
                    };
                    primitives.push(VectorPrimitive::Text {
                        pos: [cursor_x, base_y + y_off],
                        text: tok.text.clone(),
                        font_size_pt: sz,
                        bold: style.atom_label_bold,
                        italic: false,
                        color,
                    });
                    cursor_x += *w;
                }
            }
        }

        if a.lone_pairs > 0 {
            let r_lp = (style.line_width_pt * 1.15).max(0.75);
            let dist = style.atom_label_size_pt * 0.72;
            let base_angle = -PI * 0.5;
            for lp in 0..a.lone_pairs {
                let ang = base_angle + (lp as f64) * (PI * 0.5);
                let cx = p[0] + dist * ang.cos();
                let cy = p[1] + dist * ang.sin();
                let tx = -ang.sin() * (r_lp * 1.7);
                let ty = ang.cos() * (r_lp * 1.7);
                for s in [-1.0, 1.0] {
                    primitives.push(VectorPrimitive::Circle {
                        center: [cx + tx * s, cy + ty * s],
                        radius_pt: r_lp,
                        fill: Some(color),
                        stroke: None,
                        dash_pt: None,
                    });
                }
            }
        }

        if let Some(cip) = &a.cip_label {
            primitives.push(VectorPrimitive::Text {
                pos: [p[0] + 3.0, p[1] - style.atom_label_size_pt * 0.55],
                text: format!("({cip})"),
                font_size_pt: style.atom_label_size_pt * 0.65,
                bold: false,
                italic: true,
                color,
            });
        }
    }

    // 6. Reaction arrows
    for ra in &scene.reaction_arrows {
        if pt_finite(ra.from) && pt_finite(ra.to) {
            compile_reaction_arrow(&mut primitives, ra, scale, style);
        }
    }

    // 7. Curved arrows
    for ca in &scene.curved_arrows {
        if pt_finite(ca.start) && pt_finite(ca.ctrl1) && pt_finite(ca.ctrl2) && pt_finite(ca.end) {
            compile_curved_arrow(&mut primitives, ca, scale, style);
        }
    }

    // 8. Brackets
    for br in &scene.brackets {
        if pt_finite(br.min) && pt_finite(br.max) {
            compile_bracket(&mut primitives, br, scale, style);
        }
    }

    // 9. Orbitals
    for orb in &scene.orbitals {
        if pt_finite(orb.center) && orb.size_mol.is_finite() && orb.angle_deg.is_finite() {
            compile_orbital(&mut primitives, orb, scale, style);
        }
    }

    // 10. TLC plates
    for plate in &scene.tlc_plates {
        if pt_finite(plate.origin)
            && plate.width_mol.is_finite()
            && plate.height_mol.is_finite()
            && plate.width_mol > 0.0
            && plate.height_mol > 0.0
        {
            compile_tlc_plate(&mut primitives, plate, scale, style);
        }
    }

    // 11. 1D NMR spectra
    for spec in &scene.spectra_1d {
        compile_spectrum_1d(&mut primitives, spec, scale, style);
    }

    // 12. Free text
    for t in &scene.texts {
        if !pt_finite(t.pos) {
            continue;
        }
        let p = mol_to_pt(t.pos, scale);
        let sz = t
            .font_size_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(style.caption_size_pt);
        let x = if t.centered {
            p[0] - 0.5 * text_advance_pt(&t.text, sz)
        } else {
            p[0]
        };
        primitives.push(VectorPrimitive::Text {
            pos: [x, p[1] + 0.36 * sz],
            text: t.text.clone(),
            font_size_pt: sz,
            bold: t.bold,
            italic: t.italic,
            color: t.color.unwrap_or(style.foreground),
        });
    }

    // Strip any non-finite primitives produced by extreme coordinates, and strip XML 1.0
    // illegal control characters from all text primitives so SVG/PDF/PNG bounds match identically.
    primitives.retain(is_primitive_finite);
    for prim in &mut primitives {
        if let VectorPrimitive::Text { text, .. } = prim {
            *text = strip_control_chars(text);
        }
    }

    // Compute bounding box and shift into positive padded space.
    let (mut min_x, mut min_y, mut max_x, mut max_y) = primitives_bounds(&primitives);
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        min_x = 0.0;
        min_y = 0.0;
        max_x = 40.0;
        max_y = 40.0;
    }
    let pad = if style.export_padding_pt.is_finite() {
        style.export_padding_pt.max(0.0)
    } else {
        6.0
    };
    let shift_x_pt = pad - min_x;
    let shift_y_pt = pad - min_y;
    shift_primitives(&mut primitives, shift_x_pt, shift_y_pt);

    CompiledScene {
        width_pt: (max_x - min_x + 2.0 * pad).clamp(16.0, 1e6),
        height_pt: (max_y - min_y + 2.0 * pad).clamp(16.0, 1e6),
        shift_x_pt,
        shift_y_pt,
        atom_labels,
        primitives,
    }
}

fn push_arrow_line(
    out: &mut Vec<VectorPrimitive>,
    p1: [f64; 2],
    p2: [f64; 2],
    width_pt: f64,
    head_len: f64,
    color: RgbaColor,
    dash_pt: Option<[f64; 2]>,
) {
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let u = [dx / len, dy / len];
    let n = [-u[1], u[0]];
    let hl = head_len.min(0.45 * len);
    let hw = hl * 0.42;
    let base = [p2[0] - u[0] * hl, p2[1] - u[1] * hl];
    out.push(VectorPrimitive::Line {
        p1,
        p2: base,
        width_pt,
        color,
        dash_pt,
    });
    out.push(VectorPrimitive::Polygon {
        points: vec![
            p2,
            [base[0] + n[0] * hw, base[1] + n[1] * hw],
            [base[0] - n[0] * hw, base[1] - n[1] * hw],
        ],
        fill: Some(color),
        stroke: None,
    });
}

fn compile_reaction_arrow(
    out: &mut Vec<VectorPrimitive>,
    ra: &SceneReactionArrow,
    scale: f64,
    style: &DocumentStyle,
) {
    let p1 = mol_to_pt(ra.from, scale);
    let p2 = mol_to_pt(ra.to, scale);
    let color = ra.color.unwrap_or(style.foreground);
    let lw = style.line_width_pt * 1.1;
    let head = style.bond_length_pt * 0.34;
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let u = [dx / len, dy / len];
    let n = [-u[1], u[0]];

    match ra.kind {
        ArrowKind::Solid => push_arrow_line(out, p1, p2, lw, head, color, None),
        ArrowKind::Dashed => push_arrow_line(
            out,
            p1,
            p2,
            lw,
            head,
            color,
            Some([style.hash_spacing_pt * 1.2, style.hash_spacing_pt * 0.9]),
        ),
        ArrowKind::Resonance => {
            let b1 = [p1[0] + u[0] * head, p1[1] + u[1] * head];
            let b2 = [p2[0] - u[0] * head, p2[1] - u[1] * head];
            out.push(VectorPrimitive::Line {
                p1: b1,
                p2: b2,
                width_pt: lw,
                color,
                dash_pt: None,
            });
            let hw = head * 0.42;
            out.push(VectorPrimitive::Polygon {
                points: vec![
                    p2,
                    [b2[0] + n[0] * hw, b2[1] + n[1] * hw],
                    [b2[0] - n[0] * hw, b2[1] - n[1] * hw],
                ],
                fill: Some(color),
                stroke: None,
            });
            out.push(VectorPrimitive::Polygon {
                points: vec![
                    p1,
                    [b1[0] + n[0] * hw, b1[1] + n[1] * hw],
                    [b1[0] - n[0] * hw, b1[1] - n[1] * hw],
                ],
                fill: Some(color),
                stroke: None,
            });
        }
        ArrowKind::Equilibrium | ArrowKind::UnbalancedEquilibrium => {
            let off = style.double_bond_spacing_pt() * 0.55;
            let hw = head * 0.42;
            let top_l = [p1[0] - n[0] * off, p1[1] - n[1] * off];
            let top_r = [p2[0] - n[0] * off, p2[1] - n[1] * off];
            let bot_inset = if ra.kind == ArrowKind::UnbalancedEquilibrium {
                0.22 * len
            } else {
                0.0
            };
            let bot_l = [
                p1[0] + u[0] * bot_inset + n[0] * off,
                p1[1] + u[1] * bot_inset + n[1] * off,
            ];
            let bot_r = [
                p2[0] - u[0] * bot_inset + n[0] * off,
                p2[1] - u[1] * bot_inset + n[1] * off,
            ];
            out.push(VectorPrimitive::Line {
                p1: top_l,
                p2: top_r,
                width_pt: lw,
                color,
                dash_pt: None,
            });
            out.push(VectorPrimitive::Polygon {
                points: vec![
                    top_r,
                    [
                        top_r[0] - u[0] * head - n[0] * hw,
                        top_r[1] - u[1] * head - n[1] * hw,
                    ],
                    [top_r[0] - u[0] * head, top_r[1] - u[1] * head],
                ],
                fill: Some(color),
                stroke: None,
            });
            out.push(VectorPrimitive::Line {
                p1: bot_r,
                p2: bot_l,
                width_pt: lw,
                color,
                dash_pt: None,
            });
            out.push(VectorPrimitive::Polygon {
                points: vec![
                    bot_l,
                    [
                        bot_l[0] + u[0] * head + n[0] * hw,
                        bot_l[1] + u[1] * head + n[1] * hw,
                    ],
                    [bot_l[0] + u[0] * head, bot_l[1] + u[1] * head],
                ],
                fill: Some(color),
                stroke: None,
            });
        }
        ArrowKind::Retrosynthetic => {
            let off = style.double_bond_spacing_pt() * 0.65;
            let hw = head * 0.85;
            let b = [p2[0] - u[0] * head, p2[1] - u[1] * head];
            for s in [-1.0, 1.0] {
                out.push(VectorPrimitive::Line {
                    p1: [p1[0] + n[0] * off * s, p1[1] + n[1] * off * s],
                    p2: [b[0] + n[0] * off * s, b[1] + n[1] * off * s],
                    width_pt: lw,
                    color,
                    dash_pt: None,
                });
            }
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(b[0] + n[0] * hw, b[1] + n[1] * hw),
                    PathCmd::LineTo(p2[0], p2[1]),
                    PathCmd::LineTo(b[0] - n[0] * hw, b[1] - n[1] * hw),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
        }
        ArrowKind::NoGo => {
            push_arrow_line(out, p1, p2, lw, head, color, None);
            let mid = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
            let s = head * 0.7;
            out.push(VectorPrimitive::Line {
                p1: [mid[0] - s, mid[1] - s],
                p2: [mid[0] + s, mid[1] + s],
                width_pt: lw * 1.3,
                color,
                dash_pt: None,
            });
            out.push(VectorPrimitive::Line {
                p1: [mid[0] - s, mid[1] + s],
                p2: [mid[0] + s, mid[1] - s],
                width_pt: lw * 1.3,
                color,
                dash_pt: None,
            });
        }
    }

    let mid = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let sz = style.caption_size_pt * 0.85;
    if let Some(above) = &ra.above_text {
        out.push(VectorPrimitive::Text {
            pos: [mid[0] - 0.5 * text_advance_pt(above, sz), mid[1] - 4.5],
            text: above.clone(),
            font_size_pt: sz,
            bold: false,
            italic: false,
            color,
        });
    }
    if let Some(below) = &ra.below_text {
        out.push(VectorPrimitive::Text {
            pos: [mid[0] - 0.5 * text_advance_pt(below, sz), mid[1] + sz + 3.0],
            text: below.clone(),
            font_size_pt: sz,
            bold: false,
            italic: false,
            color,
        });
    }
}

fn compile_curved_arrow(
    out: &mut Vec<VectorPrimitive>,
    ca: &SceneCurvedArrow,
    scale: f64,
    style: &DocumentStyle,
) {
    let p0 = mol_to_pt(ca.start, scale);
    let p1 = mol_to_pt(ca.ctrl1, scale);
    let p2 = mol_to_pt(ca.ctrl2, scale);
    let p3 = mol_to_pt(ca.end, scale);
    let color = ca.color.unwrap_or(style.foreground);
    let lw = style.line_width_pt * 0.95;
    let dash = ca
        .dashed
        .then_some([style.hash_spacing_pt, style.hash_spacing_pt * 0.8]);
    out.push(VectorPrimitive::Path {
        cmds: vec![
            PathCmd::MoveTo(p0[0], p0[1]),
            PathCmd::CubicTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]),
        ],
        fill: None,
        stroke: Some((lw, color)),
        dash_pt: dash,
    });

    let dx = p3[0] - p2[0];
    let dy = p3[1] - p2[1];
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let u = [dx / len, dy / len];
    let n = [-u[1], u[0]];
    let hl = style.bond_length_pt * 0.25;
    let hw = hl * 0.48;
    let base = [p3[0] - u[0] * hl, p3[1] - u[1] * hl];
    let pts = match ca.kind {
        PushingArrowKind::FullTwoElectron => vec![
            p3,
            [base[0] + n[0] * hw, base[1] + n[1] * hw],
            [base[0] - n[0] * hw, base[1] - n[1] * hw],
        ],
        PushingArrowKind::FishhookOneElectron => {
            let s = if ca.fishhook_left { 1.0 } else { -1.0 };
            vec![p3, [base[0] + n[0] * hw * s, base[1] + n[1] * hw * s], base]
        }
    };
    out.push(VectorPrimitive::Polygon {
        points: pts,
        fill: Some(color),
        stroke: None,
    });
}

fn compile_bracket(
    out: &mut Vec<VectorPrimitive>,
    br: &SceneBracket,
    scale: f64,
    style: &DocumentStyle,
) {
    let a = mol_to_pt(br.min, scale);
    let b = mol_to_pt(br.max, scale);
    let min_x = a[0].min(b[0]);
    let max_x = a[0].max(b[0]);
    let min_y = a[1].min(b[1]);
    let max_y = a[1].max(b[1]);
    let h = (max_y - min_y).max(4.0);
    let lip = (h * 0.14).clamp(2.5, 10.0);
    let color = br.color.unwrap_or(style.foreground);
    let lw = style.line_width_pt * 1.1;

    match br.style {
        BracketStyle::Square => {
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(min_x + lip, min_y),
                    PathCmd::LineTo(min_x, min_y),
                    PathCmd::LineTo(min_x, max_y),
                    PathCmd::LineTo(min_x + lip, max_y),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(max_x - lip, min_y),
                    PathCmd::LineTo(max_x, min_y),
                    PathCmd::LineTo(max_x, max_y),
                    PathCmd::LineTo(max_x - lip, max_y),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
        }
        BracketStyle::Parenthesis => {
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(min_x + lip, min_y),
                    PathCmd::CubicTo(
                        min_x - lip * 0.5,
                        min_y + h * 0.25,
                        min_x - lip * 0.5,
                        max_y - h * 0.25,
                        min_x + lip,
                        max_y,
                    ),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(max_x - lip, min_y),
                    PathCmd::CubicTo(
                        max_x + lip * 0.5,
                        min_y + h * 0.25,
                        max_x + lip * 0.5,
                        max_y - h * 0.25,
                        max_x - lip,
                        max_y,
                    ),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
        }
        BracketStyle::CurlyBrace => {
            let mid_y = 0.5 * (min_y + max_y);
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(min_x + lip, min_y),
                    PathCmd::LineTo(min_x + lip * 0.3, min_y + h * 0.1),
                    PathCmd::LineTo(min_x + lip * 0.3, mid_y - lip * 0.4),
                    PathCmd::LineTo(min_x - lip * 0.3, mid_y),
                    PathCmd::LineTo(min_x + lip * 0.3, mid_y + lip * 0.4),
                    PathCmd::LineTo(min_x + lip * 0.3, max_y - h * 0.1),
                    PathCmd::LineTo(min_x + lip, max_y),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
            out.push(VectorPrimitive::Path {
                cmds: vec![
                    PathCmd::MoveTo(max_x - lip, min_y),
                    PathCmd::LineTo(max_x - lip * 0.3, min_y + h * 0.1),
                    PathCmd::LineTo(max_x - lip * 0.3, mid_y - lip * 0.4),
                    PathCmd::LineTo(max_x + lip * 0.3, mid_y),
                    PathCmd::LineTo(max_x - lip * 0.3, mid_y + lip * 0.4),
                    PathCmd::LineTo(max_x - lip * 0.3, max_y - h * 0.1),
                    PathCmd::LineTo(max_x - lip, max_y),
                ],
                fill: None,
                stroke: Some((lw, color)),
                dash_pt: None,
            });
        }
    }

    let sz = style.atom_label_size_pt * 0.78;
    if let Some(sub) = &br.subscript {
        out.push(VectorPrimitive::Text {
            pos: [max_x + 2.0, max_y + sz * 0.35],
            text: sub.clone(),
            font_size_pt: sz,
            bold: false,
            italic: false,
            color,
        });
    }
    if let Some(sup) = &br.superscript {
        out.push(VectorPrimitive::Text {
            pos: [max_x + 2.0, min_y + sz * 0.5],
            text: sup.clone(),
            font_size_pt: sz,
            bold: false,
            italic: false,
            color,
        });
    }
}

fn lobe_path(cx: f64, cy: f64, len: f64, width: f64, angle_rad: f64) -> Vec<PathCmd> {
    let ca = angle_rad.cos();
    let sa = angle_rad.sin();
    let rot = |lx: f64, ly: f64| (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca);
    let (p1x, p1y) = rot(len * 0.85, -width);
    let (p2x, p2y) = rot(len, -width * 0.4);
    let (tipx, tipy) = rot(len, 0.0);
    let (p3x, p3y) = rot(len, width * 0.4);
    let (p4x, p4y) = rot(len * 0.85, width);
    vec![
        PathCmd::MoveTo(cx, cy),
        PathCmd::CubicTo(p1x, p1y, p2x, p2y, tipx, tipy),
        PathCmd::CubicTo(p3x, p3y, p4x, p4y, cx, cy),
        PathCmd::Close,
    ]
}

fn compile_orbital(
    out: &mut Vec<VectorPrimitive>,
    orb: &SceneOrbital,
    scale: f64,
    style: &DocumentStyle,
) {
    let c = mol_to_pt(orb.center, scale);
    let len = (orb.size_mol * scale).max(4.0);
    let base_rad = -orb.angle_deg.to_radians();
    let primary = orb.color.unwrap_or(RgbaColor::rgb(29, 78, 216));
    let alt = RgbaColor::rgb(185, 28, 28);
    let (fill_a, fill_b) = match orb.shading {
        OrbitalShading::ShadedAndOpen => (Some(primary), style.background),
        OrbitalShading::DualPhaseColored => (Some(primary), Some(alt)),
        OrbitalShading::OutlineOnly => (None, None),
    };
    let stroke = Some((style.line_width_pt, style.foreground));

    match orb.orbital_type {
        OrbitalType::S => {
            out.push(VectorPrimitive::Circle {
                center: c,
                radius_pt: len * 0.55,
                fill: fill_a,
                stroke,
                dash_pt: None,
            });
        }
        OrbitalType::P => {
            out.push(VectorPrimitive::Path {
                cmds: lobe_path(c[0], c[1], len, len * 0.48, base_rad),
                fill: fill_a,
                stroke,
                dash_pt: None,
            });
            out.push(VectorPrimitive::Path {
                cmds: lobe_path(c[0], c[1], len, len * 0.48, base_rad + PI),
                fill: fill_b,
                stroke,
                dash_pt: None,
            });
        }
        OrbitalType::DClover => {
            for k in 0..4 {
                let fill = if k % 2 == 0 { fill_a } else { fill_b };
                out.push(VectorPrimitive::Path {
                    cmds: lobe_path(c[0], c[1], len, len * 0.42, base_rad + k as f64 * PI * 0.5),
                    fill,
                    stroke,
                    dash_pt: None,
                });
            }
        }
        OrbitalType::Dz2 => {
            out.push(VectorPrimitive::Circle {
                center: c,
                radius_pt: len * 0.34,
                fill: fill_b,
                stroke,
                dash_pt: None,
            });
            for k in [0.0, PI] {
                out.push(VectorPrimitive::Path {
                    cmds: lobe_path(c[0], c[1], len, len * 0.45, base_rad + k),
                    fill: fill_a,
                    stroke,
                    dash_pt: None,
                });
            }
        }
        OrbitalType::HybridSp3 => {
            out.push(VectorPrimitive::Path {
                cmds: lobe_path(c[0], c[1], len, len * 0.50, base_rad),
                fill: fill_a,
                stroke,
                dash_pt: None,
            });
            out.push(VectorPrimitive::Path {
                cmds: lobe_path(c[0], c[1], len * 0.38, len * 0.24, base_rad + PI),
                fill: fill_b,
                stroke,
                dash_pt: None,
            });
        }
    }
}

fn compile_tlc_plate(
    out: &mut Vec<VectorPrimitive>,
    plate: &SceneTlcPlate,
    scale: f64,
    style: &DocumentStyle,
) {
    let o = mol_to_pt(plate.origin, scale);
    let w = plate.width_mol * scale;
    let h = plate.height_mol * scale;
    let left = o[0];
    let top = o[1] - h;
    let bottom = o[1];
    let right = o[0] + w;
    let fg = style.foreground;
    let lw = style.line_width_pt;

    out.push(VectorPrimitive::Polygon {
        points: vec![[left, top], [right, top], [right, bottom], [left, bottom]],
        fill: style.background,
        stroke: Some((lw * 1.2, fg)),
    });

    let base_y = bottom - plate.baseline_frac * h;
    let front_y = bottom - plate.solvent_front_frac * h;
    out.push(VectorPrimitive::Line {
        p1: [left + 1.0, base_y],
        p2: [right - 1.0, base_y],
        width_pt: lw * 0.8,
        color: fg,
        dash_pt: None,
    });
    out.push(VectorPrimitive::Line {
        p1: [left + 1.0, front_y],
        p2: [right - 1.0, front_y],
        width_pt: lw * 0.8,
        color: fg,
        dash_pt: Some([2.5, 2.0]),
    });

    let n_lanes = plate
        .lane_labels
        .len()
        .max(plate.spots.iter().map(|s| s.lane + 1).max().unwrap_or(1));
    let sz = style.caption_size_pt * 0.72;
    for (i, label) in plate.lane_labels.iter().enumerate() {
        let lx = left + w * (i as f64 + 0.5) / n_lanes as f64;
        out.push(VectorPrimitive::Text {
            pos: [lx - 0.5 * text_advance_pt(label, sz), bottom + sz + 2.0],
            text: label.clone(),
            font_size_pt: sz,
            bold: false,
            italic: false,
            color: fg,
        });
    }

    if plate.show_rf_scale {
        for tick in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let ty = base_y - tick * (base_y - front_y);
            out.push(VectorPrimitive::Line {
                p1: [left - 3.0, ty],
                p2: [left, ty],
                width_pt: lw * 0.7,
                color: fg,
                dash_pt: None,
            });
        }
    }

    for spot in &plate.spots {
        if !spot.rf.is_finite() || !spot.radius_mol.is_finite() {
            continue;
        }
        let sx = left + w * (spot.lane as f64 + 0.5) / n_lanes as f64;
        let sy = base_y - spot.rf.clamp(0.0, 1.0) * (base_y - front_y);
        let r = (spot.radius_mol * scale).max(1.8);
        let c = spot.color.unwrap_or(fg);
        let (fill, stroke) = match spot.style {
            TlcSpotStyle::Solid => (Some(c), None),
            TlcSpotStyle::Hollow => (style.background, Some((lw, c))),
            TlcSpotStyle::UvActive => (Some(RgbaColor::rgba(30, 64, 175, 140)), Some((lw, c))),
            TlcSpotStyle::Faint => (Some(RgbaColor::rgba(c.r, c.g, c.b, 90)), None),
        };
        out.push(VectorPrimitive::Circle {
            center: [sx, sy],
            radius_pt: r,
            fill,
            stroke,
            dash_pt: None,
        });
        if let Some(lbl) = &spot.label {
            out.push(VectorPrimitive::Text {
                pos: [sx + r + 1.5, sy + sz * 0.3],
                text: lbl.clone(),
                font_size_pt: sz * 0.85,
                bold: false,
                italic: false,
                color: fg,
            });
        }
    }
}

fn nice_tick_step(span: f64, target_ticks: usize) -> f64 {
    let rough = span / (target_ticks.max(2) as f64);
    let exp = rough.log10().floor();
    let mag = 10.0f64.powf(exp);
    let norm = rough / mag;
    let nice = if norm <= 1.5 {
        1.0
    } else if norm <= 3.5 {
        2.0
    } else if norm <= 7.5 {
        5.0
    } else {
        10.0
    };
    (nice * mag).max(span / 20.0)
}

fn compile_spectrum_1d(
    out: &mut Vec<VectorPrimitive>,
    spec: &SceneSpectrum1D,
    scale: f64,
    style: &DocumentStyle,
) {
    // Reject non-finite ranges and geometry immediately (prevents hangs/OOMs).
    if !pt_finite(spec.origin)
        || !spec.width_mol.is_finite()
        || !spec.height_mol.is_finite()
        || !spec.ppm_min.is_finite()
        || !spec.ppm_max.is_finite()
    {
        return;
    }
    let (ppm_min, ppm_max) = if spec.ppm_min <= spec.ppm_max {
        (spec.ppm_min, spec.ppm_max)
    } else {
        (spec.ppm_max, spec.ppm_min)
    };
    let ppm_span = ppm_max - ppm_min;
    if !ppm_span.is_finite() || ppm_span < 1e-6 {
        return;
    }

    let o = mol_to_pt(spec.origin, scale);
    let w = (spec.width_mol.abs() * scale).clamp(30.0, 10_000.0);
    let h = (spec.height_mol.abs() * scale).clamp(20.0, 5_000.0);
    let left = o[0];
    let bottom = o[1];
    let top = bottom - h;
    let right = left + w;
    let fg = style.foreground;
    let lw = style.line_width_pt;
    let sz = style.caption_size_pt * 0.72;

    out.push(VectorPrimitive::Line {
        p1: [left, bottom],
        p2: [right, bottom],
        width_pt: lw,
        color: fg,
        dash_pt: None,
    });

    let ppm_to_x = |ppm: f64| left + w * (ppm_max - ppm) / ppm_span;

    if let Some(title) = &spec.title {
        out.push(VectorPrimitive::Text {
            pos: [left, top - 3.0],
            text: title.clone(),
            font_size_pt: sz * 1.1,
            bold: true,
            italic: false,
            color: fg,
        });
    }

    let mut trace: Vec<[f64; 2]> = Vec::new();
    let mut expanded: Vec<(f64, f64)> = Vec::new();
    let mhz = if spec.spectrometer_mhz.is_finite() && spec.spectrometer_mhz > 0.0 {
        spec.spectrometer_mhz
    } else {
        400.0
    };
    let lw_hz = if spec.linewidth_hz.is_finite() && spec.linewidth_hz > 0.0 {
        spec.linewidth_hz.max(0.1)
    } else {
        1.0
    };
    let gamma_ppm = (lw_hz * 0.5) / mhz;

    if !spec.custom_trace.is_empty() {
        let valid_pts: Vec<[f64; 2]> = spec
            .custom_trace
            .iter()
            .copied()
            .filter(|p| pt_finite(*p))
            .collect();
        let max_y = valid_pts.iter().map(|p| p[1].abs()).fold(1e-9f64, f64::max);
        for [ppm, y] in valid_pts {
            trace.push([ppm_to_x(ppm), bottom - (y / max_y) * h * 0.85]);
        }
    } else {
        for sig in &spec.signals {
            if !sig.ppm.is_finite() || !sig.integral.is_finite() {
                continue;
            }
            let lines = expand_multiplet_lines_hz(&sig.multiplicity, &sig.couplings_hz);
            let n_lines_amp = sig.integral.max(0.05);
            for (off_hz, amp) in lines {
                let pos = sig.ppm + off_hz / mhz;
                if pos.is_finite() {
                    expanded.push((pos, amp * n_lines_amp));
                }
            }
        }
        expanded.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Adaptive grid: uniform baseline + dense sampling around every line centre & valley.
        let mut xs: Vec<f64> = Vec::with_capacity(256 + expanded.len() * 20);
        let n_base = 256usize;
        for i in 0..=n_base {
            xs.push(ppm_max - (i as f64 / n_base as f64) * ppm_span);
        }
        let offsets = [
            -16.0, -8.0, -4.0, -2.5, -1.5, -1.0, -0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6, 1.0, 1.5,
            2.5, 4.0, 8.0, 16.0,
        ];
        for &(pos, _) in &expanded {
            for &k in &offsets {
                let p = pos + k * gamma_ppm;
                if p >= ppm_min && p <= ppm_max {
                    xs.push(p);
                }
            }
        }
        for pair in expanded.windows(2) {
            if (pair[1].0 - pair[0].0) < 8.0 * gamma_ppm {
                let mid = 0.5 * (pair[0].0 + pair[1].0);
                if mid >= ppm_min && mid <= ppm_max {
                    xs.push(mid);
                }
            }
        }
        // Sort high ppm -> low ppm (left -> right).
        xs.sort_by(|a, b| b.total_cmp(a));
        let dedup_eps = ppm_span * 1e-9;
        let mut unique_xs: Vec<f64> = Vec::with_capacity(xs.len());
        for x in xs {
            if unique_xs
                .last()
                .is_none_or(|&prev| (prev - x).abs() > dedup_eps)
            {
                unique_xs.push(x);
            }
        }
        if unique_xs.len() > 8192 {
            let step = (unique_xs.len() as f64 / 8192.0).ceil() as usize;
            let mut thinned = Vec::with_capacity(8192);
            for (idx, x) in unique_xs.into_iter().enumerate() {
                if idx % step == 0 {
                    thinned.push(x);
                }
            }
            unique_xs = thinned;
        }

        let mut ys = Vec::with_capacity(unique_xs.len());
        let mut max_y = 1e-9f64;
        for ppm in unique_xs {
            let mut y = 0.0;
            for &(pos, amp) in &expanded {
                let d = ppm - pos;
                y += amp * (gamma_ppm * gamma_ppm) / (d * d + gamma_ppm * gamma_ppm);
            }
            if y.is_finite() {
                if y > max_y {
                    max_y = y;
                }
                ys.push((ppm, y));
            }
        }
        for (ppm, y) in ys {
            trace.push([ppm_to_x(ppm), bottom - (y / max_y) * h * 0.80]);
        }
    }

    if trace.len() >= 2 {
        let mut cmds = Vec::with_capacity(trace.len());
        cmds.push(PathCmd::MoveTo(trace[0][0], trace[0][1]));
        for p in &trace[1..] {
            cmds.push(PathCmd::LineTo(p[0], p[1]));
        }
        out.push(VectorPrimitive::Path {
            cmds,
            fill: None,
            stroke: Some((lw * 0.9, RgbaColor::rgb(29, 78, 216))),
            dash_pt: None,
        });
    }

    // Cumulative analytical integral curve + numeric integral labels.
    if spec.show_integrals && !expanded.is_empty() {
        let total_int: f64 = expanded.iter().map(|&(_, amp)| amp).sum();
        if total_int > 1e-9 {
            let n_int = 160usize;
            let mut cmds = Vec::with_capacity(n_int + 1);
            for i in 0..=n_int {
                let ppm = ppm_max - (i as f64 / n_int as f64) * ppm_span;
                let mut cum = 0.0;
                for &(pos, amp) in &expanded {
                    // Integrated from ppm_max down to ppm (left-to-right).
                    let frac = 0.5 + (1.0 / PI) * ((pos - ppm) / gamma_ppm).atan();
                    cum += amp * frac;
                }
                let x = ppm_to_x(ppm);
                let y = bottom - 0.10 * h - (cum / total_int).clamp(0.0, 1.0) * h * 0.52;
                if i == 0 {
                    cmds.push(PathCmd::MoveTo(x, y));
                } else {
                    cmds.push(PathCmd::LineTo(x, y));
                }
            }
            out.push(VectorPrimitive::Path {
                cmds,
                fill: None,
                stroke: Some((lw * 0.75, RgbaColor::rgb(185, 28, 28))),
                dash_pt: None,
            });
        }
        for sig in &spec.signals {
            if !sig.ppm.is_finite() || !sig.integral.is_finite() {
                continue;
            }
            let x = ppm_to_x(sig.ppm);
            let txt = format!("{:.1}", sig.integral);
            out.push(VectorPrimitive::Text {
                pos: [x - 0.5 * text_advance_pt(&txt, sz * 0.78), bottom - 2.0],
                text: txt,
                font_size_pt: sz * 0.78,
                bold: false,
                italic: false,
                color: RgbaColor::rgb(185, 28, 28),
            });
        }
    }

    // Peak ppm and assignment labels.
    for sig in &spec.signals {
        if !sig.ppm.is_finite() {
            continue;
        }
        let x = ppm_to_x(sig.ppm);
        if spec.show_peak_labels {
            let txt = format!("{:.2}", sig.ppm);
            out.push(VectorPrimitive::Text {
                pos: [x - 0.5 * text_advance_pt(&txt, sz * 0.85), top + sz],
                text: txt,
                font_size_pt: sz * 0.85,
                bold: false,
                italic: false,
                color: fg,
            });
        }
        if let Some(assign) = &sig.assignment_label {
            if !assign.trim().is_empty() {
                out.push(VectorPrimitive::Text {
                    pos: [x - 0.5 * text_advance_pt(assign, sz * 0.82), top + 2.0],
                    text: assign.clone(),
                    font_size_pt: sz * 0.82,
                    bold: false,
                    italic: true,
                    color: fg,
                });
            }
        }
    }

    // Bounded tick generation (guaranteed <= 24 ticks even for span = 1e18).
    let ppm_step = nice_tick_step(ppm_span, 6);
    if ppm_step.is_finite() && ppm_step > 0.0 {
        let first_tick = (ppm_min / ppm_step).ceil() * ppm_step;
        let mut tick = first_tick;
        let mut emitted = 0usize;
        while tick <= ppm_max + ppm_step * 1e-6 && emitted < 24 {
            let x = ppm_to_x(tick);
            out.push(VectorPrimitive::Line {
                p1: [x, bottom],
                p2: [x, bottom + 3.0],
                width_pt: lw * 0.8,
                color: fg,
                dash_pt: None,
            });
            let lbl = if ppm_step >= 1.0 && ppm_span < 1e6 {
                format!("{tick:.0}")
            } else if ppm_span >= 1e6 {
                format!("{tick:.1e}")
            } else {
                format!("{tick:.2}")
            };
            out.push(VectorPrimitive::Text {
                pos: [
                    x - 0.5 * text_advance_pt(&lbl, sz * 0.85),
                    bottom + sz + 3.5,
                ],
                text: lbl,
                font_size_pt: sz * 0.85,
                bold: false,
                italic: false,
                color: fg,
            });
            tick += ppm_step;
            emitted += 1;
        }
    }

    // Axis nucleus label (e.g., `1H (ppm)`).
    let axis_label = if spec.nucleus.trim().is_empty() {
        "δ (ppm)".to_string()
    } else {
        format!("{} δ (ppm)", spec.nucleus.trim())
    };
    out.push(VectorPrimitive::Text {
        pos: [
            0.5 * (left + right) - 0.5 * text_advance_pt(&axis_label, sz * 0.9),
            bottom + sz * 2.25 + 4.5,
        ],
        text: axis_label,
        font_size_pt: sz * 0.9,
        bold: false,
        italic: false,
        color: fg,
    });
}

fn primitives_bounds(primitives: &[VectorPrimitive]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut expand = |x: f64, y: f64| {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    };

    for prim in primitives {
        match prim {
            VectorPrimitive::Line {
                p1, p2, width_pt, ..
            } => {
                let r = 0.5 * width_pt;
                expand(p1[0] - r, p1[1] - r);
                expand(p1[0] + r, p1[1] + r);
                expand(p2[0] - r, p2[1] - r);
                expand(p2[0] + r, p2[1] + r);
            }
            VectorPrimitive::Polygon { points, .. } => {
                for p in points {
                    expand(p[0], p[1]);
                }
            }
            VectorPrimitive::Path { cmds, .. } => {
                for cmd in cmds {
                    match *cmd {
                        PathCmd::MoveTo(x, y) | PathCmd::LineTo(x, y) => expand(x, y),
                        PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                            expand(x1, y1);
                            expand(x2, y2);
                            expand(x3, y3);
                        }
                        PathCmd::Close => {}
                    }
                }
            }
            VectorPrimitive::Circle {
                center, radius_pt, ..
            } => {
                expand(center[0] - radius_pt, center[1] - radius_pt);
                expand(center[0] + radius_pt, center[1] + radius_pt);
            }
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                ..
            } => {
                let w = text_advance_pt(text, *font_size_pt);
                expand(pos[0], pos[1] - font_size_pt * 0.85);
                expand(pos[0] + w, pos[1] + font_size_pt * 0.25);
            }
        }
    }
    (min_x, min_y, max_x, max_y)
}

fn shift_primitives(primitives: &mut [VectorPrimitive], dx: f64, dy: f64) {
    for prim in primitives {
        match prim {
            VectorPrimitive::Line { p1, p2, .. } => {
                p1[0] += dx;
                p1[1] += dy;
                p2[0] += dx;
                p2[1] += dy;
            }
            VectorPrimitive::Polygon { points, .. } => {
                for p in points {
                    p[0] += dx;
                    p[1] += dy;
                }
            }
            VectorPrimitive::Path { cmds, .. } => {
                for cmd in cmds {
                    match cmd {
                        PathCmd::MoveTo(x, y) | PathCmd::LineTo(x, y) => {
                            *x += dx;
                            *y += dy;
                        }
                        PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                            *x1 += dx;
                            *y1 += dy;
                            *x2 += dx;
                            *y2 += dy;
                            *x3 += dx;
                            *y3 += dy;
                        }
                        PathCmd::Close => {}
                    }
                }
            }
            VectorPrimitive::Circle { center, .. } => {
                center[0] += dx;
                center[1] += dy;
            }
            VectorPrimitive::Text { pos, .. } => {
                pos[0] += dx;
                pos[1] += dy;
            }
        }
    }
}

/// Strip characters forbidden by XML 1.0 §2.2 (shared by SVG, PDF, and PNG/PPM text).
fn strip_control_chars(s: &str) -> String {
    s.chars()
        .filter(|&ch| {
            let code = ch as u32;
            code == 0x09
                || code == 0x0A
                || code == 0x0D
                || (0x20..=0xD7FF).contains(&code)
                || (0xE000..=0xFFFD).contains(&code)
                || (0x10000..=0x10FFFF).contains(&code)
        })
        .collect()
}

/// Escape text strictly for XML 1.0, stripping forbidden control characters.
fn xml_escape(s: &str) -> String {
    let clean = strip_control_chars(s);
    let mut out = String::with_capacity(clean.len());
    for ch in clean.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

pub fn render_scene_svg(scene: &RenderScene, style: &DocumentStyle) -> String {
    let compiled = compile_scene_primitives(scene, style);
    let w = fmt_num(compiled.width_pt);
    let h = fmt_num(compiled.height_pt);
    let mut svg = String::with_capacity(1024);
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" width=\"{w}pt\" height=\"{h}pt\" viewBox=\"0 0 {w} {h}\">\n"
    ));

    if let Some(bg) = style.background {
        svg.push_str(&format!(
            "  <rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"{}\"/>\n",
            bg.to_svg_hex()
        ));
    }

    let font_family = xml_escape(&style.atom_label_font);
    for prim in &compiled.primitives {
        if !is_primitive_finite(prim) {
            continue;
        }
        match prim {
            VectorPrimitive::Line {
                p1,
                p2,
                width_pt,
                color,
                dash_pt,
            } => {
                let dash = dash_pt
                    .map(|d| format!(" stroke-dasharray=\"{} {}\"", fmt_num(d[0]), fmt_num(d[1])))
                    .unwrap_or_default();
                let op = if color.a < 255 {
                    format!(" stroke-opacity=\"{:.3}\"", color.a as f64 / 255.0)
                } else {
                    String::new()
                };
                svg.push_str(&format!(
                    "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\"{op}{dash}/>\n",
                    fmt_num(p1[0]),
                    fmt_num(p1[1]),
                    fmt_num(p2[0]),
                    fmt_num(p2[1]),
                    color.to_svg_hex(),
                    fmt_num(*width_pt)
                ));
            }
            VectorPrimitive::Polygon {
                points,
                fill,
                stroke,
            } => {
                let pts_str: String = points
                    .iter()
                    .map(|p| format!("{},{}", fmt_num(p[0]), fmt_num(p[1])))
                    .collect::<Vec<_>>()
                    .join(" ");
                let fill_attr = match fill {
                    Some(c) if c.a < 255 => format!(
                        "fill=\"{}\" fill-opacity=\"{:.3}\"",
                        c.to_svg_hex(),
                        c.a as f64 / 255.0
                    ),
                    Some(c) => format!("fill=\"{}\"", c.to_svg_hex()),
                    None => "fill=\"none\"".to_string(),
                };
                let stroke_attr = match stroke {
                    Some((sw, sc)) => format!(
                        " stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"",
                        sc.to_svg_hex(),
                        fmt_num(*sw)
                    ),
                    None => " stroke=\"none\"".to_string(),
                };
                svg.push_str(&format!(
                    "  <polygon points=\"{pts_str}\" {fill_attr}{stroke_attr}/>\n"
                ));
            }
            VectorPrimitive::Path {
                cmds,
                fill,
                stroke,
                dash_pt,
            } => {
                let mut d = String::new();
                for cmd in cmds {
                    match *cmd {
                        PathCmd::MoveTo(x, y) => {
                            d.push_str(&format!("M {} {} ", fmt_num(x), fmt_num(y)));
                        }
                        PathCmd::LineTo(x, y) => {
                            d.push_str(&format!("L {} {} ", fmt_num(x), fmt_num(y)));
                        }
                        PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                            d.push_str(&format!(
                                "C {} {} {} {} {} {} ",
                                fmt_num(x1),
                                fmt_num(y1),
                                fmt_num(x2),
                                fmt_num(y2),
                                fmt_num(x3),
                                fmt_num(y3)
                            ));
                        }
                        PathCmd::Close => d.push_str("Z "),
                    }
                }
                let fill_attr = match fill {
                    Some(c) if c.a < 255 => format!(
                        "fill=\"{}\" fill-opacity=\"{:.3}\"",
                        c.to_svg_hex(),
                        c.a as f64 / 255.0
                    ),
                    Some(c) => format!("fill=\"{}\"", c.to_svg_hex()),
                    None => "fill=\"none\"".to_string(),
                };
                let stroke_attr = match stroke {
                    Some((sw, sc)) => format!(
                        " stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                        sc.to_svg_hex(),
                        fmt_num(*sw)
                    ),
                    None => " stroke=\"none\"".to_string(),
                };
                let dash = dash_pt
                    .map(|ds| {
                        format!(
                            " stroke-dasharray=\"{} {}\"",
                            fmt_num(ds[0]),
                            fmt_num(ds[1])
                        )
                    })
                    .unwrap_or_default();
                svg.push_str(&format!(
                    "  <path d=\"{}\" {fill_attr}{stroke_attr}{dash}/>\n",
                    d.trim()
                ));
            }
            VectorPrimitive::Circle {
                center,
                radius_pt,
                fill,
                stroke,
                dash_pt,
            } => {
                let fill_attr = match fill {
                    Some(c) if c.a < 255 => format!(
                        "fill=\"{}\" fill-opacity=\"{:.3}\"",
                        c.to_svg_hex(),
                        c.a as f64 / 255.0
                    ),
                    Some(c) => format!("fill=\"{}\"", c.to_svg_hex()),
                    None => "fill=\"none\"".to_string(),
                };
                let stroke_attr = match stroke {
                    Some((sw, sc)) => format!(
                        " stroke=\"{}\" stroke-width=\"{}\"",
                        sc.to_svg_hex(),
                        fmt_num(*sw)
                    ),
                    None => " stroke=\"none\"".to_string(),
                };
                let dash = dash_pt
                    .map(|ds| {
                        format!(
                            " stroke-dasharray=\"{} {}\"",
                            fmt_num(ds[0]),
                            fmt_num(ds[1])
                        )
                    })
                    .unwrap_or_default();
                svg.push_str(&format!(
                    "  <circle cx=\"{}\" cy=\"{}\" r=\"{}\" {fill_attr}{stroke_attr}{dash}/>\n",
                    fmt_num(center[0]),
                    fmt_num(center[1]),
                    fmt_num(*radius_pt)
                ));
            }
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                bold,
                italic,
                color,
            } => {
                let weight = if *bold { " font-weight=\"bold\"" } else { "" };
                let fstyle = if *italic {
                    " font-style=\"italic\""
                } else {
                    ""
                };
                svg.push_str(&format!(
                    "  <text x=\"{}\" y=\"{}\" font-family=\"{font_family}\" font-size=\"{}\"{weight}{fstyle} fill=\"{}\">{}</text>\n",
                    fmt_num(pos[0]),
                    fmt_num(pos[1]),
                    fmt_num(*font_size_pt),
                    color.to_svg_hex(),
                    xml_escape(text)
                ));
            }
        }
    }

    svg.push_str("</svg>\n");
    svg
}

/// Push a PDF literal-escaped byte into `out`.
fn push_pdf_byte(out: &mut String, b: u8) {
    match b {
        b'\\' => out.push_str("\\\\"),
        b'(' => out.push_str("\\("),
        b')' => out.push_str("\\)"),
        0x20..=0x7E => out.push(b as char),
        _ => out.push_str(&format!("\\{b:03o}")),
    }
}

/// Split UTF-8 text into runs of `(is_symbol_font, escaped_pdf_bytes)` supporting
/// WinAnsiEncoding (`°`, `±`, `Å`, `µ`, `·`, `•`, accented Latin) and Symbol
/// encoding (`δ`, `α`, `β`, `γ`, `Δ`, `μ`, `→`, `←`, `↔`).
fn split_pdf_text_runs(text: &str) -> Vec<(bool, String)> {
    let mut runs: Vec<(bool, String)> = Vec::new();
    let mut push_ch = |is_sym: bool, byte: u8| {
        if let Some((last_sym, ref mut buf)) = runs.last_mut() {
            if *last_sym == is_sym {
                push_pdf_byte(buf, byte);
                return;
            }
        }
        let mut buf = String::new();
        push_pdf_byte(&mut buf, byte);
        runs.push((is_sym, buf));
    };

    for ch in strip_control_chars(text).chars() {
        match ch {
            // Printable ASCII
            c if c.is_ascii() && (c as u8) >= 0x20 => push_ch(false, c as u8),
            // WinAnsiEncoding direct Latin-1 / CP1252 glyphs
            '−' => push_ch(false, b'-'),
            '•' => push_ch(false, 0x95),
            '–' => push_ch(false, 0x96),
            '—' => push_ch(false, 0x97),
            '°' => push_ch(false, 0xB0),
            '±' => push_ch(false, 0xB1),
            'µ' => push_ch(false, 0xB5),
            '·' => push_ch(false, 0xB7),
            'Å' => push_ch(false, 0xC5),
            'ß' => push_ch(false, 0xDF),
            'à' => push_ch(false, 0xE0),
            'á' => push_ch(false, 0xE1),
            'ä' => push_ch(false, 0xE4),
            'è' => push_ch(false, 0xE8),
            'é' => push_ch(false, 0xE9),
            'ê' => push_ch(false, 0xEA),
            'ö' => push_ch(false, 0xF6),
            'ü' => push_ch(false, 0xFC),
            // Adobe Symbol font Greek & arrows
            'α' => push_ch(true, b'a'),
            'β' => push_ch(true, b'b'),
            'γ' => push_ch(true, b'g'),
            'δ' => push_ch(true, b'd'),
            'Δ' => push_ch(true, b'D'),
            'μ' => push_ch(true, b'm'),
            '↔' => push_ch(true, 0xAB),
            '←' => push_ch(true, 0xAC),
            '→' => push_ch(true, 0xAE),
            _ => push_ch(false, b'?'),
        }
    }
    runs
}

pub fn render_scene_pdf(scene: &RenderScene, style: &DocumentStyle) -> Vec<u8> {
    let compiled = compile_scene_primitives(scene, style);
    let w = compiled.width_pt;
    let h = compiled.height_pt;
    let flip_y = |y: f64| h - y;

    // Register ExtGState entries for any translucent alpha values used.
    let mut gs_map: BTreeMap<u8, String> = BTreeMap::new();
    let mut register_alpha = |a: u8| -> Option<String> {
        if a == 255 {
            return None;
        }
        let next_idx = gs_map.len() + 1;
        Some(
            gs_map
                .entry(a)
                .or_insert_with(|| format!("GS{next_idx}"))
                .clone(),
        )
    };
    for prim in &compiled.primitives {
        match prim {
            VectorPrimitive::Line { color, .. } | VectorPrimitive::Text { color, .. } => {
                register_alpha(color.a);
            }
            VectorPrimitive::Polygon { fill, stroke, .. }
            | VectorPrimitive::Path { fill, stroke, .. }
            | VectorPrimitive::Circle { fill, stroke, .. } => {
                if let Some(fc) = fill {
                    register_alpha(fc.a);
                }
                if let Some((_, sc)) = stroke {
                    register_alpha(sc.a);
                }
            }
        }
    }

    let mut content = String::with_capacity(1024);
    content.push_str("1 J 1 j\n");
    if let Some(bg) = style.background {
        let [r, g, b] = bg.to_pdf_rgb();
        content.push_str(&format!("{r:.3} {g:.3} {b:.3} rg 0 0 {w:.3} {h:.3} re f\n"));
    }

    for prim in &compiled.primitives {
        if !is_primitive_finite(prim) {
            continue;
        }
        match prim {
            VectorPrimitive::Line {
                p1,
                p2,
                width_pt,
                color,
                dash_pt,
            } => {
                let [r, g, b] = color.to_pdf_rgb();
                content.push_str("q\n");
                if let Some(gs) = gs_map.get(&color.a) {
                    content.push_str(&format!("/{gs} gs\n"));
                }
                if let Some(d) = dash_pt {
                    content.push_str(&format!("[{:.3} {:.3}] 0 d\n", d[0], d[1]));
                }
                content.push_str(&format!(
                    "{r:.3} {g:.3} {b:.3} RG {:.3} w {:.3} {:.3} m {:.3} {:.3} l S\n",
                    width_pt,
                    p1[0],
                    flip_y(p1[1]),
                    p2[0],
                    flip_y(p2[1])
                ));
                content.push_str("Q\n");
            }
            VectorPrimitive::Polygon {
                points,
                fill,
                stroke,
            } => {
                if points.len() < 2 {
                    continue;
                }
                content.push_str("q\n");
                if let Some(fc) = fill {
                    if let Some(gs) = gs_map.get(&fc.a) {
                        content.push_str(&format!("/{gs} gs\n"));
                    }
                    let [r, g, b] = fc.to_pdf_rgb();
                    content.push_str(&format!("{r:.3} {g:.3} {b:.3} rg\n"));
                }
                if let Some((sw, sc)) = stroke {
                    if fill.is_none() {
                        if let Some(gs) = gs_map.get(&sc.a) {
                            content.push_str(&format!("/{gs} gs\n"));
                        }
                    }
                    let [r, g, b] = sc.to_pdf_rgb();
                    content.push_str(&format!("{r:.3} {g:.3} {b:.3} RG {sw:.3} w\n"));
                }
                content.push_str(&format!(
                    "{:.3} {:.3} m\n",
                    points[0][0],
                    flip_y(points[0][1])
                ));
                for p in &points[1..] {
                    content.push_str(&format!("{:.3} {:.3} l\n", p[0], flip_y(p[1])));
                }
                let op = match (fill.is_some(), stroke.is_some()) {
                    (true, true) => "h B",
                    (true, false) => "h f",
                    (false, true) => "h S",
                    (false, false) => "n",
                };
                content.push_str(&format!("{op}\nQ\n"));
            }
            VectorPrimitive::Path {
                cmds,
                fill,
                stroke,
                dash_pt,
            } => {
                content.push_str("q\n");
                if let Some(d) = dash_pt {
                    content.push_str(&format!("[{:.3} {:.3}] 0 d\n", d[0], d[1]));
                }
                if let Some(fc) = fill {
                    if let Some(gs) = gs_map.get(&fc.a) {
                        content.push_str(&format!("/{gs} gs\n"));
                    }
                    let [r, g, b] = fc.to_pdf_rgb();
                    content.push_str(&format!("{r:.3} {g:.3} {b:.3} rg\n"));
                }
                if let Some((sw, sc)) = stroke {
                    if fill.is_none() {
                        if let Some(gs) = gs_map.get(&sc.a) {
                            content.push_str(&format!("/{gs} gs\n"));
                        }
                    }
                    let [r, g, b] = sc.to_pdf_rgb();
                    content.push_str(&format!("{r:.3} {g:.3} {b:.3} RG {sw:.3} w\n"));
                }
                for cmd in cmds {
                    match *cmd {
                        PathCmd::MoveTo(x, y) => {
                            content.push_str(&format!("{x:.3} {:.3} m\n", flip_y(y)));
                        }
                        PathCmd::LineTo(x, y) => {
                            content.push_str(&format!("{x:.3} {:.3} l\n", flip_y(y)));
                        }
                        PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                            content.push_str(&format!(
                                "{x1:.3} {:.3} {x2:.3} {:.3} {x3:.3} {:.3} c\n",
                                flip_y(y1),
                                flip_y(y2),
                                flip_y(y3)
                            ));
                        }
                        PathCmd::Close => content.push_str("h\n"),
                    }
                }
                let op = match (fill.is_some(), stroke.is_some()) {
                    (true, true) => "B",
                    (true, false) => "f",
                    (false, true) => "S",
                    (false, false) => "n",
                };
                content.push_str(&format!("{op}\nQ\n"));
            }
            VectorPrimitive::Circle {
                center,
                radius_pt,
                fill,
                stroke,
                dash_pt,
            } => {
                let cx = center[0];
                let cy = flip_y(center[1]);
                let r = *radius_pt;
                let k = 0.552_284_749_8 * r;
                content.push_str("q\n");
                if let Some(d) = dash_pt {
                    content.push_str(&format!("[{:.3} {:.3}] 0 d\n", d[0], d[1]));
                }
                if let Some(fc) = fill {
                    if let Some(gs) = gs_map.get(&fc.a) {
                        content.push_str(&format!("/{gs} gs\n"));
                    }
                    let [cr, cg, cb] = fc.to_pdf_rgb();
                    content.push_str(&format!("{cr:.3} {cg:.3} {cb:.3} rg\n"));
                }
                if let Some((sw, sc)) = stroke {
                    if fill.is_none() {
                        if let Some(gs) = gs_map.get(&sc.a) {
                            content.push_str(&format!("/{gs} gs\n"));
                        }
                    }
                    let [cr, cg, cb] = sc.to_pdf_rgb();
                    content.push_str(&format!("{cr:.3} {cg:.3} {cb:.3} RG {sw:.3} w\n"));
                }
                content.push_str(&format!("{:.3} {:.3} m\n", cx + r, cy));
                content.push_str(&format!(
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    cx + r,
                    cy + k,
                    cx + k,
                    cy + r,
                    cx,
                    cy + r
                ));
                content.push_str(&format!(
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    cx - k,
                    cy + r,
                    cx - r,
                    cy + k,
                    cx - r,
                    cy
                ));
                content.push_str(&format!(
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    cx - r,
                    cy - k,
                    cx - k,
                    cy - r,
                    cx,
                    cy - r
                ));
                content.push_str(&format!(
                    "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c\n",
                    cx + k,
                    cy - r,
                    cx + r,
                    cy - k,
                    cx + r,
                    cy
                ));
                let op = match (fill.is_some(), stroke.is_some()) {
                    (true, true) => "h B",
                    (true, false) => "h f",
                    (false, true) => "h S",
                    (false, false) => "n",
                };
                content.push_str(&format!("{op}\nQ\n"));
            }
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                bold,
                italic,
                color,
            } => {
                let font_id = match (*bold, *italic) {
                    (false, false) => "F1",
                    (true, false) => "F2",
                    (false, true) => "F3",
                    (true, true) => "F4",
                };
                let [r, g, b] = color.to_pdf_rgb();
                content.push_str("q ");
                if let Some(gs) = gs_map.get(&color.a) {
                    content.push_str(&format!("/{gs} gs "));
                }
                content.push_str(&format!(
                    "{r:.3} {g:.3} {b:.3} rg BT 1 0 0 1 {:.3} {:.3} Tm ",
                    pos[0],
                    flip_y(pos[1])
                ));
                for (is_sym, esc) in split_pdf_text_runs(text) {
                    let fid = if is_sym { "F5" } else { font_id };
                    content.push_str(&format!("/{fid} {font_size_pt:.3} Tf ({esc}) Tj "));
                }
                content.push_str("ET Q\n");
            }
        }
    }

    // Build ExtGState objects starting at object 10.
    let mut gs_resource = String::new();
    let mut gs_objects: Vec<String> = Vec::new();
    if !gs_map.is_empty() {
        gs_resource.push_str(" /ExtGState <<");
        for (alpha, name) in &gs_map {
            let obj_num = 10 + gs_objects.len();
            let a_val = *alpha as f64 / 255.0;
            gs_resource.push_str(&format!(" /{name} {obj_num} 0 R"));
            gs_objects.push(format!(
                "<< /Type /ExtGState /ca {a_val:.3} /CA {a_val:.3} >>"
            ));
        }
        gs_resource.push_str(" >>");
    }

    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.3} {h:.3}] /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R /F5 9 0 R >>{gs_resource} >> /Contents 4 0 R >>"
        ),
        format!(
            "<< /Length {} >>\nstream\n{content}endstream",
            content.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-BoldOblique /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_string(),
    ];
    objects.extend(gs_objects);

    let mut pdf = Vec::with_capacity(content.len() + 1024);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets = Vec::with_capacity(objects.len());
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", idx + 1).as_bytes());
    }

    let xref_offset = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

pub fn flatten_path_commands(
    cmds: &[PathCmd],
    steps_per_cubic: usize,
) -> Vec<(Vec<[f64; 2]>, bool)> {
    let steps = steps_per_cubic.max(1);
    let mut subpaths: Vec<(Vec<[f64; 2]>, bool)> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut last = [0.0, 0.0];

    for cmd in cmds {
        match *cmd {
            PathCmd::MoveTo(x, y) => {
                if !current.is_empty() {
                    subpaths.push((std::mem::take(&mut current), false));
                }
                if x.is_finite() && y.is_finite() {
                    last = [x, y];
                    current.push(last);
                }
            }
            PathCmd::LineTo(x, y) => {
                if x.is_finite() && y.is_finite() {
                    if current.is_empty() {
                        current.push(last);
                    }
                    last = [x, y];
                    current.push(last);
                }
            }
            PathCmd::CubicTo(x1, y1, x2, y2, x3, y3) => {
                if !(x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite()
                    && x3.is_finite()
                    && y3.is_finite())
                {
                    continue;
                }
                if current.is_empty() {
                    current.push(last);
                }
                let p0 = last;
                for i in 1..=steps {
                    let t = i as f64 / steps as f64;
                    let mt = 1.0 - t;
                    let x = mt * mt * mt * p0[0]
                        + 3.0 * mt * mt * t * x1
                        + 3.0 * mt * t * t * x2
                        + t * t * t * x3;
                    let y = mt * mt * mt * p0[1]
                        + 3.0 * mt * mt * t * y1
                        + 3.0 * mt * t * t * y2
                        + t * t * t * y3;
                    current.push([x, y]);
                }
                last = [x3, y3];
            }
            PathCmd::Close => {
                if !current.is_empty() {
                    subpaths.push((std::mem::take(&mut current), true));
                }
            }
        }
    }
    if !current.is_empty() {
        subpaths.push((current, false));
    }
    subpaths
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    let mut crc_buf = Vec::with_capacity(4 + payload.len());
    crc_buf.extend_from_slice(chunk_type);
    crc_buf.extend_from_slice(payload);
    out.extend_from_slice(&crc32_ieee(&crc_buf).to_be_bytes());
}

pub fn encode_rgba_png(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    let expected = width.saturating_mul(height).saturating_mul(4);
    assert!(
        rgba.len() >= expected,
        "encode_rgba_png: buffer length {} < expected {}",
        rgba.len(),
        expected
    );
    let mut out = Vec::with_capacity(64 + expected / 2);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    push_png_chunk(&mut out, b"IHDR", &ihdr);

    let row_bytes = width * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height);
    for y in 0..height {
        raw.push(0); // filter type None
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw).expect("zlib write");
    let compressed = encoder.finish().expect("zlib finish");
    push_png_chunk(&mut out, b"IDAT", &compressed);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn clamp_coord_to_idx(v: f64, max_idx: usize) -> isize {
    if !v.is_finite() {
        return 0;
    }
    v.clamp(0.0, max_idx as f64) as isize
}

fn blend_pixel(rgba: &mut [u8], w: usize, h: usize, x: isize, y: isize, c: RgbaColor, cov: f64) {
    if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
        return;
    }
    let alpha = ((c.a as f64 / 255.0) * cov).clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }
    let idx = (y as usize * w + x as usize) * 4;
    let inv = 1.0 - alpha;
    rgba[idx] = (c.r as f64 * alpha + rgba[idx] as f64 * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 1] = (c.g as f64 * alpha + rgba[idx + 1] as f64 * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 2] = (c.b as f64 * alpha + rgba[idx + 2] as f64 * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    let dst_a = rgba[idx + 3] as f64 / 255.0;
    let out_a = alpha + dst_a * inv;
    rgba[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn rasterize_line_aa(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    p1: [f64; 2],
    p2: [f64; 2],
    width_px: f64,
    color: RgbaColor,
) {
    if !pt_finite(p1) || !pt_finite(p2) || !width_px.is_finite() || w == 0 || h == 0 {
        return;
    }
    let half = 0.5 * width_px.max(0.5);
    let pad = (half + 1.5).ceil();
    let x0 = clamp_coord_to_idx(p1[0].min(p2[0]).floor() - pad, w - 1);
    let x1 = clamp_coord_to_idx(p1[0].max(p2[0]).ceil() + pad, w - 1);
    let y0 = clamp_coord_to_idx(p1[1].min(p2[1]).floor() - pad, h - 1);
    let y1 = clamp_coord_to_idx(p1[1].max(p2[1]).ceil() + pad, h - 1);

    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len_sq = dx * dx + dy * dy;

    for y in y0..=y1 {
        let py = y as f64 + 0.5;
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            let t = if len_sq > 1e-9 {
                (((px - p1[0]) * dx + (py - p1[1]) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cx = p1[0] + dx * t;
            let cy = p1[1] + dy * t;
            let dist = ((px - cx) * (px - cx) + (py - cy) * (py - cy)).sqrt();
            let cov = (half + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_pixel(rgba, w, h, x, y, color, cov);
            }
        }
    }
}

fn rasterize_line_dashed_aa(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    p1: [f64; 2],
    p2: [f64; 2],
    style: (f64, RgbaColor, Option<[f64; 2]>),
) {
    let (width_px, color, dash_px) = style;
    let Some([on_px, off_px]) = dash_px else {
        rasterize_line_aa(rgba, w, h, p1, p2, width_px, color);
        return;
    };
    let on = on_px.max(0.5);
    let off = off_px.max(0.5);
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() || len < 1e-6 {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let mut dist = 0.0;
    let period = on + off;
    while dist < len {
        let seg_end = (dist + on).min(len);
        rasterize_line_aa(
            rgba,
            w,
            h,
            [p1[0] + ux * dist, p1[1] + uy * dist],
            [p1[0] + ux * seg_end, p1[1] + uy * seg_end],
            width_px,
            color,
        );
        dist += period;
    }
}

fn point_in_poly(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn rasterize_polygon_fill(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    poly: &[[f64; 2]],
    color: RgbaColor,
) {
    if poly.len() < 3 || w == 0 || h == 0 || !poly.iter().all(|&p| pt_finite(p)) {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in poly {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let x0 = clamp_coord_to_idx(min_x.floor(), w - 1);
    let x1 = clamp_coord_to_idx(max_x.ceil(), w - 1);
    let y0 = clamp_coord_to_idx(min_y.floor(), h - 1);
    let y1 = clamp_coord_to_idx(max_y.ceil(), h - 1);

    for y in y0..=y1 {
        let py = y as f64 + 0.5;
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            if point_in_poly(px, py, poly) {
                blend_pixel(rgba, w, h, x, y, color, 1.0);
            }
        }
    }
}

fn rasterize_circle_aa(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    center: [f64; 2],
    radius_px: f64,
    fill: Option<RgbaColor>,
    stroke: Option<(f64, RgbaColor, Option<[f64; 2]>)>,
) {
    if !pt_finite(center) || !radius_px.is_finite() || w == 0 || h == 0 {
        return;
    }
    let extra = stroke.map(|(sw, _, _)| 0.5 * sw).unwrap_or(0.0);
    let pad = (radius_px + extra + 1.5).ceil();
    let x0 = clamp_coord_to_idx(center[0].floor() - pad, w - 1);
    let x1 = clamp_coord_to_idx(center[0].ceil() + pad, w - 1);
    let y0 = clamp_coord_to_idx(center[1].floor() - pad, h - 1);
    let y1 = clamp_coord_to_idx(center[1].ceil() + pad, h - 1);

    for y in y0..=y1 {
        let py = y as f64 + 0.5;
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            let dx = px - center[0];
            let dy = py - center[1];
            let dist = (dx * dx + dy * dy).sqrt();
            if let Some(fc) = fill {
                let cov = (radius_px + 0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.0 {
                    blend_pixel(rgba, w, h, x, y, fc, cov);
                }
            }
            if let Some((sw, sc, dash_px)) = stroke {
                let ring_d = (dist - radius_px).abs();
                let cov = (0.5 * sw + 0.5 - ring_d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let on_dash = if let Some([on_p, off_p]) = dash_px {
                        let arc = (dy.atan2(dx) + PI) * radius_px.max(1.0);
                        let period = (on_p + off_p).max(1.0);
                        (arc % period) < on_p.max(0.5)
                    } else {
                        true
                    };
                    if on_dash {
                        blend_pixel(rgba, w, h, x, y, sc, cov);
                    }
                }
            }
        }
    }
}

/// Clean 5x7 bitmap font covering ALL printable ASCII (uppercase + distinct lowercase + punctuation)
/// plus NMR Greek & scientific symbols (`δ α β γ Δ ° Å µ μ ± → ← ↔ − • ·`).
fn glyph_mask_5x7(ch: char) -> [u8; 7] {
    match ch {
        // Uppercase A-Z
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        // Distinct Lowercase a-z
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x10, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        // Digits 0-9
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        // Punctuation & printable ASCII symbols
        ' ' => [0x00; 7],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' | '−' | '–' | '—' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        // NMR Greek & scientific symbols
        'δ' => [0x0E, 0x10, 0x0C, 0x12, 0x11, 0x11, 0x0E],
        'α' => [0x00, 0x00, 0x0D, 0x12, 0x12, 0x12, 0x0D],
        'β' => [0x06, 0x09, 0x09, 0x0E, 0x09, 0x09, 0x1E],
        'γ' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Δ' => [0x04, 0x04, 0x0A, 0x0A, 0x11, 0x11, 0x1F],
        '°' => [0x06, 0x09, 0x06, 0x00, 0x00, 0x00, 0x00],
        'Å' => [0x04, 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11],
        'µ' | 'μ' => [0x00, 0x00, 0x12, 0x12, 0x12, 0x1E, 0x10],
        '±' => [0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x1F],
        '→' => [0x00, 0x04, 0x02, 0x1F, 0x02, 0x04, 0x00],
        '←' => [0x00, 0x04, 0x08, 0x1F, 0x08, 0x04, 0x00],
        '↔' => [0x00, 0x04, 0x0A, 0x1F, 0x0A, 0x04, 0x00],
        '•' | '·' => [0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00, 0x00],
        'é' | 'è' | 'ê' => [0x02, 0x04, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'á' | 'à' | 'ä' => [0x0A, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'ö' => [0x0A, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'ü' => [0x0A, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F],
        'ß' => [0x0E, 0x11, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}

fn glyph_active_cols(mask: &[u8; 7]) -> (usize, usize) {
    let mut min_c = 5usize;
    let mut max_c = 0usize;
    for &bits in mask {
        for col in 0..5 {
            if (bits & (1 << (4 - col))) != 0 {
                min_c = min_c.min(col);
                max_c = max_c.max(col);
            }
        }
    }
    if min_c > max_c {
        (0, 2)
    } else {
        (min_c, max_c)
    }
}

fn sample_glyph_smooth(mask: &[u8; 7], u: f64, v: f64) -> f64 {
    if !(0.0..5.0).contains(&u) || !(0.0..7.0).contains(&v) {
        return 0.0;
    }
    let col = u.floor() as usize;
    let row = v.floor() as usize;
    if (mask[row] & (1 << (4 - col))) != 0 {
        1.0
    } else {
        0.0
    }
}

fn rasterize_text(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    pos_px: [f64; 2],
    text: &str,
    size_px: f64,
    color: RgbaColor,
) {
    if !pt_finite(pos_px) || !size_px.is_finite() || size_px <= 0.0 || w == 0 || h == 0 {
        return;
    }
    let cell = (size_px * 0.72 / 7.0).max(0.5);
    let top_y = pos_px[1] - size_px * 0.72;
    let mut cx = pos_px[0];
    let clean = strip_control_chars(text);
    for ch in clean.chars() {
        if ch == ' ' {
            cx += char_advance_em(' ') * size_px;
            continue;
        }
        let mask = glyph_mask_5x7(ch);
        let (min_c, max_c) = glyph_active_cols(&mask);
        let drawn_cols = (max_c - min_c + 1) as f64;
        let drawn_w = drawn_cols * cell;
        let x_start = cx - min_c as f64 * cell;
        let px0 = clamp_coord_to_idx(cx.floor() - 1.0, w - 1);
        let px1 = clamp_coord_to_idx((cx + drawn_w).ceil() + 1.0, w);
        let py0 = clamp_coord_to_idx(top_y.floor() - 1.0, h - 1);
        let py1 = clamp_coord_to_idx((top_y + 7.0 * cell).ceil() + 1.0, h);

        // 3x3 supersampled antialiased coverage per destination pixel.
        for py in py0..py1 {
            for px in px0..px1 {
                let mut hit = 0.0;
                for sy in [0.17, 0.5, 0.83] {
                    let v = ((py as f64 + sy) - top_y) / cell;
                    for sx in [0.17, 0.5, 0.83] {
                        let u = ((px as f64 + sx) - x_start) / cell;
                        hit += sample_glyph_smooth(&mask, u, v);
                    }
                }
                let cov = hit / 9.0;
                if cov > 0.0 {
                    blend_pixel(rgba, w, h, px, py, color, cov);
                }
            }
        }
        // Guarantee advance >= drawn glyph width + crisp inter-glyph gap at every scale.
        let min_adv = drawn_w + cell.max(1.0);
        let nominal = char_advance_em(ch) * size_px;
        cx += nominal.max(min_adv);
    }
}

/// Compute the exact horizontal width drawn by the 5x7 bitmap raster font.
fn bitmap_text_width_px(text: &str, size_px: f64) -> f64 {
    let cell = (size_px * 0.72 / 7.0).max(0.5);
    let mut cx = 0.0;
    for ch in strip_control_chars(text).chars() {
        if ch == ' ' {
            cx += char_advance_em(' ') * size_px;
            continue;
        }
        let mask = glyph_mask_5x7(ch);
        let (min_c, max_c) = glyph_active_cols(&mask);
        let drawn_w = (max_c - min_c + 1) as f64 * cell;
        let min_adv = drawn_w + cell.max(1.0);
        cx += (char_advance_em(ch) * size_px).max(min_adv);
    }
    cx
}

fn rasterize_scene_rgba(
    scene: &RenderScene,
    style: &DocumentStyle,
    dpi: f64,
) -> (usize, usize, Vec<u8>) {
    let compiled = compile_scene_primitives(scene, style);
    let max_dim = 4096.0;
    let safe_dpi = if dpi.is_finite() {
        dpi.max(18.0)
    } else {
        150.0
    };
    let mut px_per_pt = (safe_dpi / 72.0).min(12.0);
    // Uniformly downscale oversized scenes to fit within 4096x4096 without cropping.
    if compiled.width_pt * px_per_pt > max_dim {
        px_per_pt = max_dim / compiled.width_pt;
    }
    if compiled.height_pt * px_per_pt > max_dim {
        px_per_pt = px_per_pt.min(max_dim / compiled.height_pt);
    }
    // Check if any right-hand atom label in the bitmap font is wider than the vector font;
    // clip/nudge it left so bonds NEVER touch the rightmost bitmap glyph (e.g. `u` of `tBu`).
    let mut raster_label_shifts: Vec<(f64, f64, f64)> = Vec::new(); // (atom_x_pt, atom_y_pt, extra_left_pt)
    for (i, lbl_opt) in compiled.atom_labels.iter().enumerate() {
        if let Some(lbl) = lbl_opt {
            if matches!(lbl.direction, LabelDirection::RightToLeft) && i < scene.atoms.len() {
                let ax = scene.atoms[i].x * style.bond_length_pt + compiled.shift_x_pt;
                let ay = -scene.atoms[i].y * style.bond_length_pt + compiled.shift_y_pt;
                let vec_w: f64 = lbl
                    .tokens
                    .iter()
                    .map(|t| {
                        let sz = match t.script {
                            ScriptKind::Normal => style.atom_label_size_pt,
                            ScriptKind::Subscript => style.subscript_size_pt(),
                            ScriptKind::Superscript => style.superscript_size_pt(),
                        };
                        text_advance_pt(&t.text, sz)
                    })
                    .sum();
                let bmp_w: f64 = lbl
                    .tokens
                    .iter()
                    .map(|t| {
                        let sz = match t.script {
                            ScriptKind::Normal => style.atom_label_size_pt,
                            ScriptKind::Subscript => style.subscript_size_pt(),
                            ScriptKind::Superscript => style.superscript_size_pt(),
                        };
                        bitmap_text_width_px(&t.text, sz * px_per_pt) / px_per_pt
                    })
                    .sum();
                let extra = (bmp_w - vec_w).max(0.0);
                if extra > 0.1 {
                    raster_label_shifts.push((ax, ay, extra));
                }
            }
        }
    }
    let width = ((compiled.width_pt * px_per_pt).ceil() as usize).clamp(1, 4096);
    let height = ((compiled.height_pt * px_per_pt).ceil() as usize).clamp(1, 4096);
    let mut rgba = vec![0u8; width * height * 4];
    if let Some(bg) = style.background {
        for chunk in rgba.chunks_exact_mut(4) {
            chunk[0] = bg.r;
            chunk[1] = bg.g;
            chunk[2] = bg.b;
            chunk[3] = bg.a;
        }
    }

    for prim in &compiled.primitives {
        if !is_primitive_finite(prim) {
            continue;
        }
        match prim {
            VectorPrimitive::Line {
                p1,
                p2,
                width_pt,
                color,
                dash_pt,
            } => {
                let dash_px = dash_pt.map(|d| [d[0] * px_per_pt, d[1] * px_per_pt]);
                rasterize_line_dashed_aa(
                    &mut rgba,
                    width,
                    height,
                    [p1[0] * px_per_pt, p1[1] * px_per_pt],
                    [p2[0] * px_per_pt, p2[1] * px_per_pt],
                    (width_pt * px_per_pt, *color, dash_px),
                );
            }
            VectorPrimitive::Polygon {
                points,
                fill,
                stroke,
            } => {
                let scaled: Vec<[f64; 2]> = points
                    .iter()
                    .map(|p| [p[0] * px_per_pt, p[1] * px_per_pt])
                    .collect();
                if let Some(fc) = fill {
                    rasterize_polygon_fill(&mut rgba, width, height, &scaled, *fc);
                }
                if let Some((sw, sc)) = stroke {
                    for i in 0..scaled.len() {
                        rasterize_line_aa(
                            &mut rgba,
                            width,
                            height,
                            scaled[i],
                            scaled[(i + 1) % scaled.len()],
                            sw * px_per_pt,
                            *sc,
                        );
                    }
                }
            }
            VectorPrimitive::Path {
                cmds,
                fill,
                stroke,
                dash_pt,
            } => {
                let dash_px = dash_pt.map(|d| [d[0] * px_per_pt, d[1] * px_per_pt]);
                let polys = flatten_path_commands(cmds, 12);
                for (pts, closed) in polys {
                    let scaled: Vec<[f64; 2]> = pts
                        .iter()
                        .map(|p| [p[0] * px_per_pt, p[1] * px_per_pt])
                        .collect();
                    if closed {
                        if let Some(fc) = fill {
                            rasterize_polygon_fill(&mut rgba, width, height, &scaled, *fc);
                        }
                    }
                    if let Some((sw, sc)) = stroke {
                        let count = if closed {
                            scaled.len()
                        } else {
                            scaled.len().saturating_sub(1)
                        };
                        for i in 0..count {
                            rasterize_line_dashed_aa(
                                &mut rgba,
                                width,
                                height,
                                scaled[i],
                                scaled[(i + 1) % scaled.len()],
                                (sw * px_per_pt, *sc, dash_px),
                            );
                        }
                    }
                }
            }
            VectorPrimitive::Circle {
                center,
                radius_pt,
                fill,
                stroke,
                dash_pt,
            } => {
                let dash_px = dash_pt.map(|d| [d[0] * px_per_pt, d[1] * px_per_pt]);
                rasterize_circle_aa(
                    &mut rgba,
                    width,
                    height,
                    [center[0] * px_per_pt, center[1] * px_per_pt],
                    radius_pt * px_per_pt,
                    *fill,
                    stroke.map(|(sw, sc)| (sw * px_per_pt, sc, dash_px)),
                );
            }
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                color,
                ..
            } => {
                let extra_left_pt = raster_label_shifts
                    .iter()
                    .find(|&&(ax, ay, _)| {
                        (pos[0] - ax).abs() < 40.0
                            && (pos[1] - ay).abs() < 12.0
                            && pos[0] <= ax + 4.0
                    })
                    .map(|&(_, _, ex)| ex)
                    .unwrap_or(0.0);
                rasterize_text(
                    &mut rgba,
                    width,
                    height,
                    [(pos[0] - extra_left_pt) * px_per_pt, pos[1] * px_per_pt],
                    text,
                    font_size_pt * px_per_pt,
                    *color,
                );
            }
        }
    }

    (width, height, rgba)
}

pub fn render_scene_png(scene: &RenderScene, style: &DocumentStyle, dpi: f64) -> Vec<u8> {
    let (w, h, rgba) = rasterize_scene_rgba(scene, style, dpi);
    encode_rgba_png(w, h, &rgba)
}

pub fn render_scene_png_default(scene: &RenderScene, style: &DocumentStyle) -> Vec<u8> {
    render_scene_png(scene, style, 300.0)
}

pub fn render_scene_ppm(scene: &RenderScene, style: &DocumentStyle, dpi: f64) -> Vec<u8> {
    let (w, h, rgba) = rasterize_scene_rgba(scene, style, dpi);
    let header = format!("P6\n{w} {h}\n255\n");
    let mut out = Vec::with_capacity(header.len() + w * h * 3);
    out.extend_from_slice(header.as_bytes());
    for chunk in rgba.chunks_exact(4) {
        out.extend_from_slice(&chunk[0..3]);
    }
    out
}
