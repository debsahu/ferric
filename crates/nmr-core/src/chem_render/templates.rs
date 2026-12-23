//! Built-in 2D chemical structure templates, polygon builders, and peptide generator.
//!
//! # Provenance
//! Original clean-room Rust implementation based on standard geometric ring
//! construction, 3D-projected chair cyclohexane conformational conventions,
//! IUPAC 1-letter/3-letter proteinogenic amino acid codes, and IUPAC CIP
//! `(R)/(S)` L-amino acid stereochemistry.
//! - Spec 26 (`docs/specs/26-clean-room-2d-chem-engine.md`)

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use super::svg_pdf::{
    BondOrder, BondStereo, OrbitalShading, OrbitalType, RenderScene, SceneAtom, SceneBond,
    SceneOrbital, SceneTlcPlate, TlcSpot, TlcSpotStyle,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemplateCategory {
    Rings,
    Heterocycles,
    ConformersAndBicyclics,
    Biomolecules,
    OrganometallicsAndLabware,
}

impl TemplateCategory {
    pub const ALL: &'static [TemplateCategory] = &[
        TemplateCategory::Rings,
        TemplateCategory::Heterocycles,
        TemplateCategory::ConformersAndBicyclics,
        TemplateCategory::Biomolecules,
        TemplateCategory::OrganometallicsAndLabware,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TemplateCategory::Rings => "Rings",
            TemplateCategory::Heterocycles => "Heterocycles",
            TemplateCategory::ConformersAndBicyclics => "Conformers & Bicyclics",
            TemplateCategory::Biomolecules => "Biomolecules",
            TemplateCategory::OrganometallicsAndLabware => "Organometallics & Labware",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChairAtomSproutAngles {
    pub atom_index: usize,
    pub axial_angle_deg: f64,
    pub equatorial_angle_deg: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructureTemplate {
    pub id: String,
    pub name: String,
    pub category: TemplateCategory,
    pub keywords: Vec<String>,
    pub scene: RenderScene,
    pub chair_sprouts: Vec<ChairAtomSproutAngles>,
}

#[derive(Debug, Clone)]
pub struct TemplateLibrary {
    pub templates: Vec<StructureTemplate>,
}

impl Default for TemplateLibrary {
    fn default() -> Self {
        Self::builtin()
    }
}

fn find_bond_idx(scene: &RenderScene, a: usize, b: usize) -> Option<usize> {
    scene
        .bonds
        .iter()
        .position(|bnd| (bnd.a == a && bnd.b == b) || (bnd.a == b && bnd.b == a))
}

fn set_bond_order(scene: &mut RenderScene, a: usize, b: usize, order: BondOrder) {
    if let Some(idx) = find_bond_idx(scene, a, b) {
        scene.bonds[idx].order = order;
    }
}

fn add_template(
    out: &mut Vec<StructureTemplate>,
    id: &str,
    name: &str,
    category: TemplateCategory,
    keywords: &[&str],
    scene: RenderScene,
) {
    out.push(StructureTemplate {
        id: id.to_string(),
        name: name.to_string(),
        category,
        keywords: keywords.iter().map(|s| (*s).to_string()).collect(),
        scene,
        chair_sprouts: Vec::new(),
    });
}

fn build_hetero_5(heteros: &[(usize, &str)], doubles: &[(usize, usize)]) -> RenderScene {
    let mut s = regular_polygon_scene(5, 0.0, 0.0, PI * 0.5, false);
    for &(idx, sym) in heteros {
        s.atoms[idx].label = sym.to_string();
    }
    for &(a, b) in doubles {
        set_bond_order(&mut s, a, b, BondOrder::Double);
    }
    s
}

fn build_hetero_6(heteros: &[(usize, &str)]) -> RenderScene {
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    for &(idx, sym) in heteros {
        s.atoms[idx].label = sym.to_string();
    }
    s
}

fn build_naphthalene() -> RenderScene {
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    // Bond (1,2) is Single (0=(0,1) D, 1=(1,2) S, 2=(2,3) D, 3=(3,4) S, 4=(4,5) D, 5=(5,0) S).
    // Fuse on bond 0 (double bond (0,1)) -> alternating Kekule on second ring.
    fuse_polygon_on_bond(&mut s, 0, 6, true);
    s
}

fn build_anthracene() -> RenderScene {
    let mut s = build_naphthalene();
    // Bond 3 is (3,4) Single, opposite bond 0. Both atoms 3 and 4 already have double bonds.
    fuse_polygon_on_bond(&mut s, 3, 6, true);
    s
}

fn build_phenanthrene() -> RenderScene {
    let mut s = build_naphthalene();
    // Fuse on bond 2 (Double (2,3)) for bent phenanthrene (C14H10).
    fuse_polygon_on_bond(&mut s, 2, 6, true);
    s
}

fn build_indole() -> RenderScene {
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    // Fuse 5-ring on bond 1 (Single (1,2))? Better: bond 0 (Double (0,1)) shared!
    let ring = fuse_polygon_on_bond(&mut s, 0, 5, false);
    // ring = [0, 1, n0, n1, n2]. Put NH at n0, C=C double bond between n1 and n2 (C8H7N).
    s.atoms[ring[2]].label = "N".to_string();
    set_bond_order(&mut s, ring[3], ring[4], BondOrder::Double);
    s
}

fn build_quinoline() -> RenderScene {
    let mut s = build_naphthalene();
    // Put pyridine N adjacent to ring junction (atom 6).
    s.atoms[6].label = "N".to_string();
    s
}

fn build_purine() -> RenderScene {
    // Accurate 9H-purine: C5H4N4
    // Pyrimidine ring (6-membered): atoms 0..6, alternating double bonds.
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    // Bonds: (0,1)D, (1,2)S, (2,3)D, (3,4)S, (4,5)D, (5,0)S
    // Put N at 1 and 3 on the pyrimidine side (atoms 0 and 5 will be fused C4=C5 junction).
    // Wait: junction bond is (4,5)D -> C4=C5. Pyrimidine N1 at 2, N3 at 0.
    // Verify atom-by-atom for C5H4N4:
    //   5 = C5 (junction, double to 4=C4)
    //   4 = C4 (junction, double to 5=C5)
    //   3 = N3 (double to 2=C2)
    //   2 = C2 (double to 3=N3) -> C2H
    //   1 = N1 (single to 2=C2, single to 0=C6? Check: (0,1)D, (1,2)S -> N1=C6-C5 -> exact!)
    //   0 = C6 (double to 1=N1, single to 5=C5) -> C6H
    s.atoms[1].label = "N".to_string(); // N1
    s.atoms[3].label = "N".to_string(); // N3
    let imp = fuse_polygon_on_bond(&mut s, 4, 5, false);
    // imp = [4, 5, x0, x1, x2] attached to 5=C5 and 4=C4.
    // x0 (adjacent to C5) = N7, x1 = C8, x2 (adjacent to C4) = N9H.
    s.atoms[imp[2]].label = "N".to_string(); // N7
    s.atoms[imp[4]].label = "N".to_string(); // N9 (NH)
    set_bond_order(&mut s, imp[2], imp[3], BondOrder::Double); // N7=C8
    s
}

fn build_boat_cyclohexane() -> RenderScene {
    let mut s = RenderScene::new();
    let coords = [
        (-1.20, 0.35),  // C0 prow (up)
        (-0.52, -0.35), // C1 bottom-left
        (0.52, -0.35),  // C2 bottom-right
        (1.20, 0.35),   // C3 stern (up)
        (0.52, 0.55),   // C4 back-right
        (-0.52, 0.55),  // C5 back-left
    ];
    for (x, y) in coords {
        s.add_atom(SceneAtom::carbon(x, y));
    }
    for i in 0..6 {
        s.add_bond(SceneBond::single(i, (i + 1) % 6));
    }
    s
}

fn build_adamantane() -> RenderScene {
    // Classic clean 2D adamantane (C10H16, 4 bridgehead CH, 6 CH2, zero overlaps).
    let mut s = RenderScene::new();
    let coords = [
        (-1.00, 0.58),  // 0 bridgehead top-left
        (0.00, 1.15),   // 1 CH2 top
        (1.00, 0.58),   // 2 bridgehead top-right
        (1.00, -0.58),  // 3 CH2 bottom-right
        (0.00, -1.15),  // 4 bridgehead bottom
        (-1.00, -0.58), // 5 CH2 bottom-left
        (-0.50, -0.25), // 6 CH2 inner-left
        (0.00, 0.15),   // 7 bridgehead center
        (0.50, -0.25),  // 8 CH2 inner-right
        (0.00, -0.55),  // 9 CH2 inner-bottom (connects 4 and 7? Wait: verify connectivity!)
    ];
    // Standard adamantane adjacency: 4 bridgeheads {0, 2, 4, 7}; 6 CH2s {1, 3, 5, 6, 8, 9}
    // Bridgehead pairs connected by 1 CH2:
    //   0-1-2
    //   2-3-4
    //   4-5-0
    //   0-6-7
    //   2-8-7
    //   4-9-7
    // Adjust 6, 7, 8, 9 positions so all distances >= 0.55 and visually crisp:
    let _ = coords;
    let pts = [
        (-1.25, 0.65),  // 0 bridgehead
        (0.00, 1.30),   // 1 CH2 (0-2)
        (1.25, 0.65),   // 2 bridgehead
        (1.25, -0.65),  // 3 CH2 (2-4)
        (0.00, -1.35),  // 4 bridgehead
        (-1.25, -0.65), // 5 CH2 (4-0)
        (-0.62, 0.15),  // 6 CH2 (0-7)
        (0.00, -0.10),  // 7 bridgehead
        (0.62, 0.15),   // 8 CH2 (2-7)
        (0.00, -0.75),  // 9 CH2 (4-7)
    ];
    for (x, y) in pts {
        s.add_atom(SceneAtom::carbon(x, y));
    }
    for (a, b) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),
        (0, 6),
        (6, 7),
        (2, 8),
        (8, 7),
        (4, 9),
        (9, 7),
    ] {
        s.add_bond(SceneBond::single(a, b));
    }
    s
}

fn build_decalin(trans: bool) -> RenderScene {
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, false);
    fuse_polygon_on_bond(&mut s, 1, 6, false);
    // Bridgehead atoms are 1 and 2. Add explicit H atoms with wedge/hash stereo.
    let c1 = [s.atoms[1].x, s.atoms[1].y];
    let c2 = [s.atoms[2].x, s.atoms[2].y];
    let h1 = s.add_atom(SceneAtom::new("H", c1[0] + 0.0, c1[1] + 0.85));
    let h2 = s.add_atom(SceneAtom::new("H", c2[0] + 0.0, c2[1] - 0.85));
    s.add_bond(SceneBond::wedge(1, h1));
    if trans {
        s.add_bond(SceneBond::hash(2, h2));
    } else {
        s.add_bond(SceneBond::wedge(2, h2));
    }
    s
}

fn build_steroid_core() -> RenderScene {
    // Classic gonane / cyclopentanoperhydrophenanthrene (C17H28).
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, false); // Ring A (0..5)
    let b_ring = fuse_polygon_on_bond(&mut s, 5, 6, false); // Ring B shares (5,0)
    let bc_bond = find_bond_idx(&s, b_ring[2], b_ring[3]).unwrap();
    let c_ring = fuse_polygon_on_bond(&mut s, bc_bond, 6, false); // Ring C
    let cd_bond = find_bond_idx(&s, c_ring[2], c_ring[3]).unwrap();
    fuse_polygon_on_bond(&mut s, cd_bond, 5, false); // Ring D
    s
}

fn build_spiro_5_5() -> RenderScene {
    // Spiro[4.4]nonane (C9H16): two cyclopentanes sharing atom 0.
    let mut s = regular_polygon_scene(5, -0.85, 0.0, 0.0, false);
    let r2 = regular_polygon_scene(5, 0.85, 0.0, PI, false);
    let shared_x = s.atoms[0].x;
    let shared_y = s.atoms[0].y;
    let dx = shared_x - r2.atoms[0].x;
    let dy = shared_y - r2.atoms[0].y;
    let mut idx_map = Vec::with_capacity(5);
    idx_map.push(0usize);
    for a in &r2.atoms[1..] {
        idx_map.push(s.add_atom(SceneAtom::carbon(a.x + dx, a.y + dy)));
    }
    for b in &r2.bonds {
        s.add_bond(SceneBond::single(idx_map[b.a], idx_map[b.b]));
    }
    s
}

fn build_glucopyranose_haworth(alpha: bool) -> RenderScene {
    // D-Glucopyranose Haworth projection (C6H12O6) with clean separation (C3 HO clear of C4/C5).
    let mut s = RenderScene::new();
    let ring = [
        ("O", 0.62, 0.72),   // 0: O5 (back-right)
        ("C", 1.48, 0.00),   // 1: C1 (anomeric, right)
        ("C", 0.64, -0.72),  // 2: C2 (front-right)
        ("C", -0.64, -0.72), // 3: C3 (front-left)
        ("C", -1.48, 0.00),  // 4: C4 (left)
        ("C", -0.62, 0.72),  // 5: C5 (back-left)
    ];
    for (sym, x, y) in ring {
        s.add_atom(SceneAtom::new(sym, x, y));
    }
    for i in 0..6 {
        let mut b = SceneBond::single(i, (i + 1) % 6);
        if i == 2 {
            b.stereo = BondStereo::Bold;
        }
        s.add_bond(b);
    }
    // C1-OH: alpha = down, beta = up.
    let oh1_y = if alpha { -0.88 } else { 0.88 };
    let oh1 = s.add_atom(SceneAtom::new("O", 1.72, oh1_y));
    s.add_bond(SceneBond::single(1, oh1));
    // C2-OH: down
    let oh2 = s.add_atom(SceneAtom::new("O", 0.64, -1.58));
    s.add_bond(SceneBond::single(2, oh2));
    // C3-OH: up (placed clear of both C4 ring bond and C5 corner)
    let oh3 = s.add_atom(SceneAtom::new("O", -0.35, -0.02));
    s.add_bond(SceneBond::single(3, oh3));
    // C4-OH: down
    let oh4 = s.add_atom(SceneAtom::new("O", -1.72, -0.88));
    s.add_bond(SceneBond::single(4, oh4));
    // C5-CH2OH: up
    let c6 = s.add_atom(SceneAtom::carbon(-0.84, 1.62));
    s.add_bond(SceneBond::single(5, c6));
    let oh6 = s.add_atom(SceneAtom::new("O", 0.02, 2.02));
    s.add_bond(SceneBond::single(c6, oh6));
    s
}

fn build_beta_d_glucopyranose_chair() -> RenderScene {
    // 4C1 beta-D-Glucopyranose chair conformer (C1..C5 substituents: up, down, up, down, up).
    // Ring order: C4(0) -> C5(1) -> O5(2) -> C1(3) -> C2(4) -> C3(5).
    // O5 at back-right, C4 raised left end, C1 lowered right end; every ring and equatorial
    // bond has exact length 1.000, every equatorial bond is parallel to the ring bond 1 step away,
    // and steeper 72 deg ring edges give an 8.7 pt vertical gap between C4-OH and C3-OH in ACS 1996.
    let mut s = RenderScene::new();
    let ring = [
        ("C", -1.1393, 0.4755),  // 0: C4 (raised left, UP)
        ("C", -0.1545, 0.3019),  // 1: C5 (back-left, DOWN)
        ("O", 0.8303, 0.4755),   // 2: O5 (back-right, UP)
        ("C", 1.1393, -0.4755),  // 3: C1 (lowered right, DOWN)
        ("C", 0.1545, -0.3019),  // 4: C2 (front-right, UP)
        ("C", -0.8303, -0.4755), // 5: C3 (front-left, DOWN)
    ];
    for (sym, x, y) in ring {
        s.add_atom(SceneAtom::new(sym, x, y));
    }
    for i in 0..6 {
        s.add_bond(SceneBond::single(i, (i + 1) % 6));
    }
    // Equatorial substituents (strictly alternating C1:up, C2:down, C3:up, C4:down, C5:up):
    let oh4 = s.add_atom(SceneAtom::new("O", -2.1241, 0.3019)); // C4-OH down-left eq (dy=-0.174)
    s.add_bond(SceneBond::single(0, oh4));
    let c6 = s.add_atom(SceneAtom::carbon(-0.4635, 1.2529)); // C5-CH2OH up-left eq (dy=+0.951)
    s.add_bond(SceneBond::single(1, c6));
    let oh6 = s.add_atom(SceneAtom::new("O", 0.4365, 1.6929));
    s.add_bond(SceneBond::single(c6, oh6));
    let oh1 = s.add_atom(SceneAtom::new("O", 2.1241, -0.3019)); // C1-OH beta up-right eq (dy=+0.174)
    s.add_bond(SceneBond::single(3, oh1));
    let oh2 = s.add_atom(SceneAtom::new("O", 0.4635, -1.2529)); // C2-OH down-right eq (dy=-0.951)
    s.add_bond(SceneBond::single(4, oh2));
    let oh3 = s.add_atom(SceneAtom::new("O", -1.8151, -0.3019)); // C3-OH up-left eq (dy=+0.174)
    s.add_bond(SceneBond::single(5, oh3));
    s
}

fn build_beta_d_ribofuranose() -> RenderScene {
    // Beta-D-Ribofuranose (C5H10O5).
    let mut s = RenderScene::new();
    let ring = [
        ("O", 0.00, 0.72),   // 0: O4
        ("C", 0.92, 0.08),   // 1: C1
        ("C", 0.56, -0.78),  // 2: C2
        ("C", -0.56, -0.78), // 3: C3
        ("C", -0.92, 0.08),  // 4: C4
    ];
    for (sym, x, y) in ring {
        s.add_atom(SceneAtom::new(sym, x, y));
    }
    for i in 0..5 {
        let mut b = SceneBond::single(i, (i + 1) % 5);
        if i == 2 {
            b.stereo = BondStereo::Bold;
        }
        s.add_bond(b);
    }
    let oh1 = s.add_atom(SceneAtom::new("O", 1.15, 0.98)); // beta = up
    s.add_bond(SceneBond::single(1, oh1));
    let oh2 = s.add_atom(SceneAtom::new("O", 0.56, -1.68)); // down
    s.add_bond(SceneBond::single(2, oh2));
    let oh3 = s.add_atom(SceneAtom::new("O", -0.56, -1.68)); // down
    s.add_bond(SceneBond::single(3, oh3));
    let c5 = s.add_atom(SceneAtom::carbon(-1.25, 0.95)); // up
    s.add_bond(SceneBond::single(4, c5));
    let oh5 = s.add_atom(SceneAtom::new("O", -2.12, 1.35));
    s.add_bond(SceneBond::single(c5, oh5));
    s
}

fn build_adenosine() -> RenderScene {
    // Adenosine (C10H13N5O4): ribofuranose + adenine linked via N9-C1' glycosidic bond.
    let mut s = build_beta_d_ribofuranose();
    // Remove C1'-OH (atom 5) and replace with adenine base.
    s.atoms.remove(5);
    s.bonds.retain(|b| b.a != 5 && b.b != 5);
    for b in &mut s.bonds {
        if b.a > 5 {
            b.a -= 1;
        }
        if b.b > 5 {
            b.b -= 1;
        }
    }
    let mut base = build_purine();
    // Add exocyclic NH2 at C6 (atom 0 in purine).
    let c6 = [base.atoms[0].x, base.atoms[0].y];
    let nh2 = base.add_atom(SceneAtom::new("N", c6[0], c6[1] + 1.0));
    base.add_bond(SceneBond::single(0, nh2));
    // Connect ribose C1' (idx 1) to purine N9 (idx 8 in base) with bond length ~1.055.
    let c1 = [s.atoms[1].x, s.atoms[1].y];
    let n9 = [base.atoms[8].x, base.atoms[8].y];
    let offset = s.merge_at(&base, c1[0] + 0.55 - n9[0], c1[1] + 0.90 - n9[1]);
    s.add_bond(SceneBond::single(1, offset + 8));
    s
}

fn build_atp() -> RenderScene {
    // Adenosine triphosphate (C10H16N5O13P3).
    let mut s = build_adenosine();
    // Replace O5' (atom 8) attachment with triphosphate chain P-O-P-O-P.
    let mut prev_o = 8usize;
    let mut x = s.atoms[prev_o].x;
    let y = s.atoms[prev_o].y;
    for step in 0..3 {
        x -= 1.0;
        let p = s.add_atom(SceneAtom::new("P", x, y));
        s.add_bond(SceneBond::single(prev_o, p));
        let o_up = s.add_atom(SceneAtom::new("O", x, y + 0.95));
        s.add_bond(SceneBond::double(p, o_up));
        let o_dn = s.add_atom(SceneAtom::new("O", x, y - 0.95));
        s.add_bond(SceneBond::single(p, o_dn));
        if step < 2 {
            x -= 1.0;
            let o_br = s.add_atom(SceneAtom::new("O", x, y));
            s.add_bond(SceneBond::single(p, o_br));
            prev_o = o_br;
        } else {
            let o_term = s.add_atom(SceneAtom::new("O", x - 1.0, y));
            s.add_bond(SceneBond::single(p, o_term));
        }
    }
    s
}

fn build_ferrocene() -> RenderScene {
    let mut s = regular_polygon_scene(5, 0.0, 1.35, PI * 0.5, false);
    let bottom = regular_polygon_scene(5, 0.0, -1.35, -PI * 0.5, false);
    let base = s.merge_at(&bottom, 0.0, 0.0);
    let fe = s.add_atom(SceneAtom::new("Fe", 0.0, 0.0));
    let mut top_c = SceneAtom::carbon(0.0, 1.35);
    top_c.multi_center_atoms = (0..5).collect();
    let tc = s.add_atom(top_c);
    let mut bot_c = SceneAtom::carbon(0.0, -1.35);
    bot_c.multi_center_atoms = (base..base + 5).collect();
    let bc = s.add_atom(bot_c);
    s.aromatic_circles.push((0..5).collect());
    s.aromatic_circles.push((base..base + 5).collect());
    let mut b1 = SceneBond::single(tc, fe);
    b1.stereo = BondStereo::Dashed;
    let mut b2 = SceneBond::single(bc, fe);
    b2.stereo = BondStereo::Dashed;
    s.add_bond(b1);
    s.add_bond(b2);
    s
}

fn build_square_planar() -> RenderScene {
    let mut s = RenderScene::new();
    let m = s.add_atom(SceneAtom::new("Pt", 0.0, 0.0));
    for (sym, dx, dy, exp_h, is_dative) in [
        ("Cl", -1.25, 0.0, Some(0), false),
        ("Cl", 1.25, 0.0, Some(0), false),
        ("N", 0.0, 1.25, Some(3), true),
        ("N", 0.0, -1.25, Some(3), true),
    ] {
        let mut l = SceneAtom::new(sym, dx, dy);
        l.explicit_h = exp_h;
        let li = s.add_atom(l);
        if is_dative {
            s.add_bond(SceneBond::dative(li, m));
        } else {
            s.add_bond(SceneBond::single(li, m));
        }
    }
    s
}

fn build_octahedral() -> RenderScene {
    let mut s = RenderScene::new();
    let m = s.add_atom(SceneAtom::new("Co", 0.0, 0.0));
    let mut add_nh3 = |dx: f64, dy: f64| {
        let mut a = SceneAtom::new("N", dx, dy);
        a.explicit_h = Some(3);
        s.add_atom(a)
    };
    let l_top = add_nh3(0.0, 1.25);
    let l_bot = add_nh3(0.0, -1.25);
    let l_fl = add_nh3(-1.05, -0.60);
    let l_fr = add_nh3(1.05, -0.60);
    let l_bl = add_nh3(-1.05, 0.60);
    let l_br = add_nh3(1.05, 0.60);
    s.add_bond(SceneBond::single(m, l_top));
    s.add_bond(SceneBond::single(m, l_bot));
    s.add_bond(SceneBond::wedge(m, l_fl));
    s.add_bond(SceneBond::wedge(m, l_fr));
    s.add_bond(SceneBond::hash(m, l_bl));
    s.add_bond(SceneBond::hash(m, l_br));
    s
}

fn build_orbital_scene(ot: OrbitalType) -> RenderScene {
    let mut s = RenderScene::new();
    s.orbitals.push(SceneOrbital {
        center: [0.0, 0.0],
        size_mol: 1.5,
        angle_deg: 90.0,
        orbital_type: ot,
        shading: OrbitalShading::ShadedAndOpen,
        color: None,
    });
    s
}

impl TemplateLibrary {
    pub fn builtin() -> Self {
        let mut templates = Vec::with_capacity(72);

        // --- Rings (11) ---
        for (id, name, n, alt_double, kw) in [
            (
                "cyclopropane",
                "Cyclopropane",
                3usize,
                false,
                &["ring", "c3"][..],
            ),
            ("cyclobutane", "Cyclobutane", 4, false, &["ring", "c4"]),
            ("cyclopentane", "Cyclopentane", 5, false, &["ring", "c5"]),
            ("cyclohexane", "Cyclohexane", 6, false, &["ring", "c6"]),
            ("cycloheptane", "Cycloheptane", 7, false, &["ring", "c7"]),
            ("cyclooctane", "Cyclooctane", 8, false, &["ring", "c8"]),
            (
                "cyclopentadiene",
                "Cyclopentadiene",
                5,
                true,
                &["ring", "diene", "cp"],
            ),
            (
                "benzene",
                "Benzene",
                6,
                true,
                &["aromatic", "phenyl", "aryl", "c6h6"],
            ),
        ] {
            add_template(
                &mut templates,
                id,
                name,
                TemplateCategory::Rings,
                kw,
                regular_polygon_scene(n, 0.0, 0.0, PI * 0.5, alt_double),
            );
        }
        add_template(
            &mut templates,
            "naphthalene",
            "Naphthalene",
            TemplateCategory::Rings,
            &["aromatic", "pah", "bicyclic", "fused"],
            build_naphthalene(),
        );
        add_template(
            &mut templates,
            "anthracene",
            "Anthracene",
            TemplateCategory::Rings,
            &["aromatic", "pah", "tricyclic", "fused"],
            build_anthracene(),
        );
        add_template(
            &mut templates,
            "phenanthrene",
            "Phenanthrene",
            TemplateCategory::Rings,
            &["aromatic", "pah", "tricyclic", "fused"],
            build_phenanthrene(),
        );

        // --- Heterocycles (14) ---
        add_template(
            &mut templates,
            "pyridine",
            "Pyridine",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "n"],
            build_hetero_6(&[(3, "N")]),
        );
        add_template(
            &mut templates,
            "pyrimidine",
            "Pyrimidine",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "nucleobase"],
            build_hetero_6(&[(2, "N"), (4, "N")]),
        );
        add_template(
            &mut templates,
            "pyrazine",
            "Pyrazine",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "n"],
            build_hetero_6(&[(0, "N"), (3, "N")]),
        );
        add_template(
            &mut templates,
            "pyridazine",
            "Pyridazine",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "n"],
            build_hetero_6(&[(0, "N"), (1, "N")]),
        );
        add_template(
            &mut templates,
            "pyrrole",
            "Pyrrole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "n"],
            build_hetero_5(&[(0, "N")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "furan",
            "Furan",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "o"],
            build_hetero_5(&[(0, "O")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "thiophene",
            "Thiophene",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "s"],
            build_hetero_5(&[(0, "S")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "imidazole",
            "Imidazole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "his"],
            build_hetero_5(&[(0, "N"), (2, "N")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "pyrazole",
            "Pyrazole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "n"],
            build_hetero_5(&[(0, "N"), (1, "N")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "oxazole",
            "Oxazole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "o", "n"],
            build_hetero_5(&[(0, "O"), (2, "N")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "thiazole",
            "Thiazole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "s", "n"],
            build_hetero_5(&[(0, "S"), (2, "N")], &[(1, 2), (3, 4)]),
        );
        add_template(
            &mut templates,
            "indole",
            "Indole",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "fused", "trp"],
            build_indole(),
        );
        add_template(
            &mut templates,
            "quinoline",
            "Quinoline",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "fused", "n"],
            build_quinoline(),
        );
        add_template(
            &mut templates,
            "purine",
            "Purine",
            TemplateCategory::Heterocycles,
            &["heterocycle", "aromatic", "nucleobase", "dna"],
            build_purine(),
        );

        // --- Conformers & Bicyclics (9) ---
        for (id, name, flip) in [
            ("chair_cyclohexane_1", "Chair Cyclohexane 1", false),
            ("chair_cyclohexane_2", "Chair Cyclohexane 2 (Flipped)", true),
        ] {
            let s = make_chair_cyclohexane_scene(flip);
            let mut sprouts = Vec::new();
            for idx in 0..s.atoms.len() {
                if let Some(sv) = chair_sprout_vectors(&s, idx) {
                    sprouts.push(ChairAtomSproutAngles {
                        atom_index: idx,
                        axial_angle_deg: sv.axial[1].atan2(sv.axial[0]).to_degrees(),
                        equatorial_angle_deg: sv.equatorial[1].atan2(sv.equatorial[0]).to_degrees(),
                    });
                }
            }
            templates.push(StructureTemplate {
                id: id.to_string(),
                name: name.to_string(),
                category: TemplateCategory::ConformersAndBicyclics,
                keywords: vec!["conformer", "chair", "cyclohexane", "axial", "equatorial"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: sprouts,
            });
        }
        add_template(
            &mut templates,
            "boat_cyclohexane",
            "Boat Cyclohexane",
            TemplateCategory::ConformersAndBicyclics,
            &["conformer", "boat", "cyclohexane"],
            build_boat_cyclohexane(),
        );
        {
            // Standard bicyclo[2.2.1]heptane (norbornane) with CH2 bridge across the middle.
            let mut s = RenderScene::new();
            for (x, y) in [
                (0.0, 1.00),     // 0: C1 bridgehead (top)
                (-0.866, 0.50),  // 1: C2 CH2 (top-left)
                (-0.866, -0.50), // 2: C3 CH2 (bottom-left)
                (0.0, -1.00),    // 3: C4 bridgehead (bottom)
                (0.866, -0.50),  // 4: C5 CH2 (bottom-right)
                (0.866, 0.50),   // 5: C6 CH2 (top-right)
                (0.22, 0.0),     // 6: C7 CH2 bridge across the middle
            ] {
                s.add_atom(SceneAtom::carbon(x, y));
            }
            for (a, b) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 0),
                (0, 6),
                (6, 3),
            ] {
                s.add_bond(SceneBond::single(a, b));
            }
            add_template(
                &mut templates,
                "norbornane",
                "Norbornane",
                TemplateCategory::ConformersAndBicyclics,
                &["bicyclic", "bridged"],
                s,
            );
        }
        add_template(
            &mut templates,
            "adamantane",
            "Adamantane",
            TemplateCategory::ConformersAndBicyclics,
            &["cage", "polycyclic", "diamondoid"],
            build_adamantane(),
        );
        add_template(
            &mut templates,
            "trans_decalin",
            "trans-Decalin",
            TemplateCategory::ConformersAndBicyclics,
            &["bicyclic", "fused", "decalin"],
            build_decalin(true),
        );
        add_template(
            &mut templates,
            "cis_decalin",
            "cis-Decalin",
            TemplateCategory::ConformersAndBicyclics,
            &["bicyclic", "fused", "decalin"],
            build_decalin(false),
        );
        add_template(
            &mut templates,
            "steroid_core",
            "Steroid Core (Gonane)",
            TemplateCategory::ConformersAndBicyclics,
            &["steroid", "tetracyclic", "gonane"],
            build_steroid_core(),
        );
        add_template(
            &mut templates,
            "spiro_5_5",
            "Spiro[4.4]nonane",
            TemplateCategory::ConformersAndBicyclics,
            &["spiro", "bicyclic"],
            build_spiro_5_5(),
        );

        // --- Biomolecules (27: all 20 L-amino acids + sugars + nucleotides + beta turn) ---
        for (id, name, code) in [
            ("l_glycine", "L-Glycine", "Gly"),
            ("l_alanine", "L-Alanine", "Ala"),
            ("l_valine", "L-Valine", "Val"),
            ("l_leucine", "L-Leucine", "Leu"),
            ("l_isoleucine", "L-Isoleucine", "Ile"),
            ("l_proline", "L-Proline", "Pro"),
            ("l_phenylalanine", "L-Phenylalanine", "Phe"),
            ("l_tryptophan", "L-Tryptophan", "Trp"),
            ("l_methionine", "L-Methionine", "Met"),
            ("l_serine", "L-Serine", "Ser"),
            ("l_threonine", "L-Threonine", "Thr"),
            ("l_cysteine", "L-Cysteine", "Cys"),
            ("l_tyrosine", "L-Tyrosine", "Tyr"),
            ("l_asparagine", "L-Asparagine", "Asn"),
            ("l_glutamine", "L-Glutamine", "Gln"),
            ("l_aspartate", "L-Aspartate", "Asp"),
            ("l_glutamate", "L-Glutamate", "Glu"),
            ("l_lysine", "L-Lysine", "Lys"),
            ("l_arginine", "L-Arginine", "Arg"),
            ("l_histidine", "L-Histidine", "His"),
        ] {
            add_template(
                &mut templates,
                id,
                name,
                TemplateCategory::Biomolecules,
                &["amino acid", "protein", "chiral", "l-amino-acid"],
                build_peptide_scene(&[code]),
            );
        }
        add_template(
            &mut templates,
            "alpha_d_glucopyranose_haworth",
            "α-D-Glucopyranose (Haworth)",
            TemplateCategory::Biomolecules,
            &["sugar", "glucose", "pyranose", "haworth"],
            build_glucopyranose_haworth(true),
        );
        add_template(
            &mut templates,
            "beta_d_glucopyranose_haworth",
            "β-D-Glucopyranose (Haworth)",
            TemplateCategory::Biomolecules,
            &["sugar", "glucose", "pyranose", "haworth"],
            build_glucopyranose_haworth(false),
        );
        add_template(
            &mut templates,
            "beta_d_glucopyranose_chair",
            "β-D-Glucopyranose (Chair)",
            TemplateCategory::Biomolecules,
            &["sugar", "glucose", "pyranose", "chair"],
            build_beta_d_glucopyranose_chair(),
        );
        add_template(
            &mut templates,
            "beta_d_ribofuranose",
            "β-D-Ribofuranose",
            TemplateCategory::Biomolecules,
            &["sugar", "ribose", "furanose", "rna"],
            build_beta_d_ribofuranose(),
        );
        add_template(
            &mut templates,
            "adenosine",
            "Adenosine",
            TemplateCategory::Biomolecules,
            &["nucleoside", "purine", "rna"],
            build_adenosine(),
        );
        add_template(
            &mut templates,
            "atp",
            "ATP",
            TemplateCategory::Biomolecules,
            &["nucleotide", "triphosphate", "energy"],
            build_atp(),
        );
        add_template(
            &mut templates,
            "peptide_beta_turn",
            "Peptide β-Turn (Gly-Ala-Val-Ser)",
            TemplateCategory::Biomolecules,
            &["peptide", "protein", "beta-turn", "backbone"],
            build_peptide_scene(&["Gly", "Ala", "Val", "Ser"]),
        );

        // --- Organometallics & Labware (9) ---
        add_template(
            &mut templates,
            "ferrocene",
            "Ferrocene",
            TemplateCategory::OrganometallicsAndLabware,
            &["organometallic", "sandwich", "fe", "metallocene"],
            build_ferrocene(),
        );
        add_template(
            &mut templates,
            "square_planar_complex",
            "Square-Planar Pt(II) Complex",
            TemplateCategory::OrganometallicsAndLabware,
            &["organometallic", "coordination", "pt", "cisplatin"],
            build_square_planar(),
        );
        add_template(
            &mut templates,
            "octahedral_complex",
            "Octahedral Co(III) Complex",
            TemplateCategory::OrganometallicsAndLabware,
            &["organometallic", "coordination", "co"],
            build_octahedral(),
        );
        {
            let mut s = RenderScene::new();
            s.tlc_plates.push(SceneTlcPlate {
                origin: [0.0, 0.0],
                width_mol: 4.0,
                height_mol: 5.5,
                lane_labels: vec!["SM".into(), "Co".into(), "Rxn".into()],
                baseline_frac: 0.14,
                solvent_front_frac: 0.88,
                show_rf_scale: true,
                spots: vec![
                    TlcSpot {
                        lane: 0,
                        rf: 0.35,
                        radius_mol: 0.16,
                        tailing: 0.0,
                        style: TlcSpotStyle::Solid,
                        label: None,
                        color: None,
                    },
                    TlcSpot {
                        lane: 1,
                        rf: 0.35,
                        radius_mol: 0.16,
                        tailing: 0.0,
                        style: TlcSpotStyle::Solid,
                        label: None,
                        color: None,
                    },
                    TlcSpot {
                        lane: 1,
                        rf: 0.72,
                        radius_mol: 0.16,
                        tailing: 0.0,
                        style: TlcSpotStyle::UvActive,
                        label: None,
                        color: None,
                    },
                    TlcSpot {
                        lane: 2,
                        rf: 0.72,
                        radius_mol: 0.16,
                        tailing: 0.0,
                        style: TlcSpotStyle::Solid,
                        label: None,
                        color: None,
                    },
                ],
            });
            add_template(
                &mut templates,
                "tlc_plate",
                "TLC Plate",
                TemplateCategory::OrganometallicsAndLabware,
                &["labware", "tlc", "chromatography", "rf"],
                s,
            );
        }
        add_template(
            &mut templates,
            "orbital_s",
            "s Orbital",
            TemplateCategory::OrganometallicsAndLabware,
            &["orbital", "mo"],
            build_orbital_scene(OrbitalType::S),
        );
        add_template(
            &mut templates,
            "orbital_p",
            "p Orbital",
            TemplateCategory::OrganometallicsAndLabware,
            &["orbital", "mo"],
            build_orbital_scene(OrbitalType::P),
        );
        add_template(
            &mut templates,
            "orbital_d",
            "d Clover Orbital",
            TemplateCategory::OrganometallicsAndLabware,
            &["orbital", "mo"],
            build_orbital_scene(OrbitalType::DClover),
        );
        add_template(
            &mut templates,
            "orbital_dz2",
            "dz² Orbital",
            TemplateCategory::OrganometallicsAndLabware,
            &["orbital", "mo"],
            build_orbital_scene(OrbitalType::Dz2),
        );
        add_template(
            &mut templates,
            "orbital_sp3",
            "sp³ Hybrid Orbital",
            TemplateCategory::OrganometallicsAndLabware,
            &["orbital", "hybrid"],
            build_orbital_scene(OrbitalType::HybridSp3),
        );

        Self { templates }
    }

    pub fn get(&self, id_or_name: &str) -> Option<&StructureTemplate> {
        let q = id_or_name.trim().to_ascii_lowercase();
        self.templates
            .iter()
            .find(|t| t.id.to_ascii_lowercase() == q || t.name.to_ascii_lowercase() == q)
    }

    pub fn by_category(&self, cat: TemplateCategory) -> Vec<&StructureTemplate> {
        self.templates
            .iter()
            .filter(|t| t.category == cat)
            .collect()
    }

    pub fn search(&self, query: &str) -> Vec<&StructureTemplate> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.templates.iter().collect();
        }
        self.templates
            .iter()
            .filter(|t| {
                t.id.to_ascii_lowercase().contains(&q)
                    || t.name.to_ascii_lowercase().contains(&q)
                    || t.category.name().to_ascii_lowercase().contains(&q)
                    || t.keywords
                        .iter()
                        .any(|k| k.to_ascii_lowercase().contains(&q))
            })
            .collect()
    }
}

/// Build a regular `n`-gon with unit edge length; vertices run **clockwise**
/// from `start_angle_rad` (y pointing up). For odd `n` with `alternating_double = true`,
/// no atom ever receives two double bonds.
pub fn regular_polygon_scene(
    n: usize,
    cx: f64,
    cy: f64,
    start_angle_rad: f64,
    alternating_double: bool,
) -> RenderScene {
    let mut scene = RenderScene::new();
    if n < 3 {
        return scene;
    }
    let radius = 0.5 / (PI / n as f64).sin();
    let step = 2.0 * PI / n as f64;
    for i in 0..n {
        let a = start_angle_rad - i as f64 * step; // clockwise in y-up coords
        scene.add_atom(SceneAtom::carbon(
            cx + radius * a.cos(),
            cy + radius * a.sin(),
        ));
    }
    for i in 0..n {
        let order = if alternating_double && n >= 4 && i % 2 == 0 && (i + 1 < n) {
            BondOrder::Double
        } else {
            BondOrder::Single
        };
        scene.add_bond(SceneBond::new(i, (i + 1) % n, order));
    }
    scene
}

/// Fuse a regular `m`-gon onto `scene.bonds[bond_idx]` on the outward side of the scene.
/// Returns **all `m` ring atom indices** as `[a, b, new_0, ..., new_{m-3}]`.
/// When `aromatic = true`, adds alternating `Single`/`Double` Kekulé bonds
/// (never `BondOrder::Aromatic`).
pub fn fuse_polygon_on_bond(
    scene: &mut RenderScene,
    bond_idx: usize,
    m: usize,
    aromatic: bool,
) -> Vec<usize> {
    if m < 3 || bond_idx >= scene.bonds.len() {
        return Vec::new();
    }
    let a_idx = scene.bonds[bond_idx].a;
    let b_idx = scene.bonds[bond_idx].b;
    if a_idx >= scene.atoms.len() || b_idx >= scene.atoms.len() {
        return Vec::new();
    }
    let pa = [scene.atoms[a_idx].x, scene.atoms[a_idx].y];
    let pb = [scene.atoms[b_idx].x, scene.atoms[b_idx].y];
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let edge_len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
    let centroid = scene.atom_centroid();

    let n1 = [-dy / edge_len, dx / edge_len];
    let n2 = [dy / edge_len, -dx / edge_len];
    let d1 = (mid[0] - centroid[0]) * n1[0] + (mid[1] - centroid[1]) * n1[1];
    let outward = if d1 >= 0.0 { n1 } else { n2 };

    let apothem = 0.5 * edge_len / (PI / m as f64).tan();
    let radius = 0.5 * edge_len / (PI / m as f64).sin();
    let cx = mid[0] + outward[0] * apothem;
    let cy = mid[1] + outward[1] * apothem;

    let ang_a = (pa[1] - cy).atan2(pa[0] - cx);
    let ang_b = (pb[1] - cy).atan2(pb[0] - cx);
    let mut delta = ang_b - ang_a;
    while delta <= -PI {
        delta += 2.0 * PI;
    }
    while delta > PI {
        delta -= 2.0 * PI;
    }
    // Step in the SAME angular direction as (b - a) to travel around the FAR side back to a.
    let step = if delta >= 0.0 {
        2.0 * PI / m as f64
    } else {
        -2.0 * PI / m as f64
    };

    let shared_is_double = scene.bonds[bond_idx].order == BondOrder::Double;
    let a_has_double = scene
        .bonds
        .iter()
        .any(|bnd| bnd.order == BondOrder::Double && (bnd.a == a_idx || bnd.b == a_idx));
    let b_has_double = scene
        .bonds
        .iter()
        .any(|bnd| bnd.order == BondOrder::Double && (bnd.a == b_idx || bnd.b == b_idx));

    let num_new_edges = m - 1;
    let mut edge_orders = vec![BondOrder::Single; num_new_edges];
    if aromatic {
        let start_with_single = shared_is_double || b_has_double;
        for (k, slot) in edge_orders.iter_mut().enumerate() {
            let want_double = if start_with_single {
                k % 2 == 1
            } else {
                k % 2 == 0
            };
            let hits_a_double = k + 1 == num_new_edges && (shared_is_double || a_has_double);
            let hits_b_double = k == 0 && (shared_is_double || b_has_double);
            if want_double && !hits_a_double && !hits_b_double {
                *slot = BondOrder::Double;
            }
        }
    }

    let mut ring_atoms = Vec::with_capacity(m);
    ring_atoms.push(a_idx);
    ring_atoms.push(b_idx);
    let mut prev = b_idx;
    for (k, &ord) in edge_orders.iter().enumerate().take(m - 2) {
        let ang = ang_b + (k + 1) as f64 * step;
        let idx = scene.add_atom(SceneAtom::carbon(
            cx + radius * ang.cos(),
            cy + radius * ang.sin(),
        ));
        scene.add_bond(SceneBond::new(prev, idx, ord));
        ring_atoms.push(idx);
        prev = idx;
    }
    scene.add_bond(SceneBond::new(prev, a_idx, edge_orders[m - 2]));
    ring_atoms
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChairSproutVectors {
    pub axial: [f64; 2],
    pub equatorial: [f64; 2],
    pub next_recommended: [f64; 2],
}

/// Exact centrosymmetric textbook chair cyclohexane with uniform unit bond length (`1.000`),
/// strictly parallel opposite bonds, and unambiguously alternating axial directions:
/// C0=down, C1=up, C2=down, C3=up, C4=down, C5=up.
pub fn make_chair_cyclohexane_scene(flip: bool) -> RenderScene {
    let mut scene = RenderScene::new();
    // Generated from exact unit edge vectors at (55 deg, -10 deg, 10 deg).
    let mut coords = [
        (-1.2716, -0.4096), // C0 down
        (-0.6980, 0.4096),  // C1 up
        (0.2868, 0.2359),   // C2 down
        (1.2716, 0.4096),   // C3 up
        (0.6980, -0.4096),  // C4 down
        (-0.2868, -0.2359), // C5 up
    ];
    if flip {
        for p in &mut coords {
            p.1 = -p.1;
        }
    }
    for (x, y) in coords {
        scene.add_atom(SceneAtom::carbon(x, y));
    }
    for i in 0..6 {
        scene.add_bond(SceneBond::single(i, (i + 1) % 6));
    }
    scene
}

pub fn chair_sprout_vectors(scene: &RenderScene, atom_idx: usize) -> Option<ChairSproutVectors> {
    let atom = scene.atoms.get(atom_idx)?;
    let mut neighbors = Vec::new();
    for b in &scene.bonds {
        if b.a == atom_idx && b.b < scene.atoms.len() {
            neighbors.push(b.b);
        } else if b.b == atom_idx && b.a < scene.atoms.len() {
            neighbors.push(b.a);
        }
    }
    if neighbors.len() < 2 {
        return None;
    }
    // Use ring-only neighbor y-average if already substituted (prevents substituent bias).
    let ring_ny: Vec<f64> = neighbors
        .iter()
        .filter(|&&n| scene.bonds.iter().filter(|b| b.a == n || b.b == n).count() >= 2)
        .map(|&n| scene.atoms[n].y)
        .collect();
    let avg_ny = if ring_ny.len() >= 2 {
        ring_ny.iter().sum::<f64>() / ring_ny.len() as f64
    } else {
        neighbors.iter().map(|&n| scene.atoms[n].y).sum::<f64>() / neighbors.len() as f64
    };
    let is_up = atom.y >= avg_ny;

    let axial = if is_up { [0.0, 1.0] } else { [0.0, -1.0] };
    let centroid = scene.atom_centroid();
    let out_x = if atom.x - centroid[0] >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let eq_ang = if is_up {
        -19.5f64.to_radians()
    } else {
        19.5f64.to_radians()
    };
    let equatorial = [out_x * eq_ang.cos(), eq_ang.sin()];
    // Per Spec 26 §3.1: axial for unsubstituted ring atom, equatorial once substituted.
    let next_recommended = if neighbors.len() <= 2 {
        axial
    } else {
        equatorial
    };
    Some(ChairSproutVectors {
        axial,
        equatorial,
        next_recommended,
    })
}

pub fn normalize_amino_acid_code(code: &str) -> Option<&'static str> {
    let cleaned = code.trim().to_ascii_lowercase();
    match cleaned.as_str() {
        "g" | "gly" | "glycine" => Some("Gly"),
        "a" | "ala" | "alanine" => Some("Ala"),
        "v" | "val" | "valine" => Some("Val"),
        "l" | "leu" | "leucine" => Some("Leu"),
        "i" | "ile" | "isoleucine" => Some("Ile"),
        "p" | "pro" | "proline" => Some("Pro"),
        "f" | "phe" | "phenylalanine" => Some("Phe"),
        "w" | "trp" | "tryptophan" => Some("Trp"),
        "m" | "met" | "methionine" => Some("Met"),
        "s" | "ser" | "serine" => Some("Ser"),
        "t" | "thr" | "threonine" => Some("Thr"),
        "c" | "cys" | "cysteine" => Some("Cys"),
        "y" | "tyr" | "tyrosine" => Some("Tyr"),
        "n" | "asn" | "asparagine" => Some("Asn"),
        "q" | "gln" | "glutamine" => Some("Gln"),
        "d" | "asp" | "aspartate" | "aspartic" => Some("Asp"),
        "e" | "glu" | "glutamate" | "glutamic" => Some("Glu"),
        "k" | "lys" | "lysine" => Some("Lys"),
        "r" | "arg" | "arginine" => Some("Arg"),
        "h" | "his" | "histidine" => Some("His"),
        _ => None,
    }
}

pub fn parse_peptide_sequence(seq: &str) -> Vec<&'static str> {
    let trimmed = seq.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let has_delim = trimmed
        .chars()
        .any(|c| matches!(c, '-' | ',' | ';' | '/' | ' ' | '\t' | '\n'));
    if has_delim {
        trimmed
            .split(['-', ',', ';', '/', ' ', '\t', '\n'])
            .filter_map(|tok| {
                let t = tok.trim();
                if t.is_empty() {
                    None
                } else {
                    // Preserve unknown residues as canonical IUPAC "Xaa" instead of dropping them.
                    Some(normalize_amino_acid_code(t).unwrap_or("Xaa"))
                }
            })
            .collect()
    } else {
        trimmed
            .chars()
            .filter_map(|c| {
                let mut buf = [0u8; 4];
                normalize_amino_acid_code(c.encode_utf8(&mut buf))
            })
            .collect()
    }
}

/// Helper to grow a chain of explicit atoms away from `(x, y)` in direction `dir` (up=+1 or down=-1).
fn add_sidechain(
    scene: &mut RenderScene,
    n_idx: usize,
    ca_idx: usize,
    dir: f64,
    code: &str,
    has_prev: bool,
) {
    if code == "Gly" {
        return;
    }
    let ca_x = scene.atoms[ca_idx].x;
    let ca_y = scene.atoms[ca_idx].y;
    let dx = 30.0f64.to_radians().cos();
    let dy = 0.5 * dir;

    // Proline closes a 5-membered pyrrolidine ring onto N-CA.
    // - Standalone / N-terminal (`!has_prev`): exact regular pentagon (all bonds 1.000).
    // - Internal X-Pro (`has_prev`): shifted slightly right away from previous C=O so every
    //   non-bonded pair stays >= 0.97 units apart with zero clashes.
    if code == "Pro" {
        let pa = [scene.atoms[n_idx].x, scene.atoms[n_idx].y];
        let pb = [scene.atoms[ca_idx].x, scene.atoms[ca_idx].y];
        if has_prev {
            let cd = scene.add_atom(SceneAtom::carbon(pa[0], pa[1] + 0.95 * dir));
            let cg = scene.add_atom(SceneAtom::carbon(pa[0] + 0.42, pa[1] + 1.72 * dir));
            let cb = scene.add_atom(SceneAtom::carbon(pa[0] + dx + 0.30, pa[1] + 1.35 * dir));
            let mut ca_cb = SceneBond::single(ca_idx, cb);
            ca_cb.stereo = if dir > 0.0 {
                BondStereo::UpWedge
            } else {
                BondStereo::DownHash
            };
            scene.add_bond(ca_cb);
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd));
            scene.add_bond(SceneBond::single(cd, n_idx));
            return;
        }
        let dx_e = pb[0] - pa[0];
        let dy_e = pb[1] - pa[1];
        let elen = (dx_e * dx_e + dy_e * dy_e).sqrt().max(1e-6);
        let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
        let n1 = [-dy_e / elen, dx_e / elen];
        let n2 = [dy_e / elen, -dx_e / elen];
        let outward = if n1[1] * dir >= 0.0 { n1 } else { n2 };
        let apothem = 0.5 * elen / (PI / 5.0).tan();
        let radius = 0.5 * elen / (PI / 5.0).sin();
        let cx = mid[0] + outward[0] * apothem;
        let cy = mid[1] + outward[1] * apothem;
        let ang_a = (pa[1] - cy).atan2(pa[0] - cx);
        let ang_b = (pb[1] - cy).atan2(pb[0] - cx);
        let mut delta = ang_b - ang_a;
        while delta <= -PI {
            delta += 2.0 * PI;
        }
        while delta > PI {
            delta -= 2.0 * PI;
        }
        let step = if delta >= 0.0 {
            2.0 * PI / 5.0
        } else {
            -2.0 * PI / 5.0
        };
        let mut prev = ca_idx;
        for k in 1..4 {
            let ang = ang_b + k as f64 * step;
            let idx = scene.add_atom(SceneAtom::carbon(
                cx + radius * ang.cos(),
                cy + radius * ang.sin(),
            ));
            let mut bnd = SceneBond::single(prev, idx);
            if k == 1 {
                bnd.stereo = if dir > 0.0 {
                    BondStereo::UpWedge
                } else {
                    BondStereo::DownHash
                };
            }
            scene.add_bond(bnd);
            prev = idx;
        }
        scene.add_bond(SceneBond::single(prev, n_idx));
        return;
    }

    // L-stereochemistry at C-alpha:
    //   dir > 0 (even residue, CA at peak, N->C->R is CCW) -> UpWedge (H back) => L (S, Cys R)
    //   dir < 0 (odd residue, CA at valley, N->C->R is CW) -> DownHash (H front) => L (S, Cys R)
    let cb = scene.add_atom(SceneAtom::carbon(ca_x, ca_y + dir));
    let mut ca_cb = SceneBond::single(ca_idx, cb);
    ca_cb.stereo = if dir > 0.0 {
        BondStereo::UpWedge
    } else {
        BondStereo::DownHash
    };
    scene.add_bond(ca_cb);

    let bx = scene.atoms[cb].x;
    let by = scene.atoms[cb].y;

    match code {
        "Ala" => {}
        "Ser" => {
            let og = scene.add_atom(SceneAtom::new("O", bx + dx, by + dy));
            scene.add_bond(SceneBond::single(cb, og));
        }
        "Cys" => {
            let sg = scene.add_atom(SceneAtom::new("S", bx + dx, by + dy));
            scene.add_bond(SceneBond::single(cb, sg));
        }
        "Thr" => {
            // Exact (2S, 3R)-Threonine at BOTH even (dir=+1) and odd (dir=-1):
            //   even: OH up-left (150°), CA down (270°), Me up-right (30°) -> 1->2->3 CCW -> H front => OH DownHash
            //   odd:  OH down-left (210°), CA up (90°), Me down-right (330°) -> 1->2->3 CW -> H back => OH UpWedge
            let oh = scene.add_atom(SceneAtom::new("O", bx - dx, by + dy));
            let cg2 = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let mut oh_b = SceneBond::single(cb, oh);
            oh_b.stereo = if dir > 0.0 {
                BondStereo::DownHash
            } else {
                BondStereo::UpWedge
            };
            scene.add_bond(oh_b);
            scene.add_bond(SceneBond::single(cb, cg2));
        }
        "Val" => {
            let cg1 = scene.add_atom(SceneAtom::carbon(bx - dx, by + dy));
            let cg2 = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            scene.add_bond(SceneBond::single(cb, cg1));
            scene.add_bond(SceneBond::single(cb, cg2));
        }
        "Ile" => {
            // Exact (2S, 3S)-Isoleucine at BOTH even (dir=+1) and odd (dir=-1):
            //   even: CA(1) down (270°), Et(2) up-right (30°), Me(3) up-left (150°) -> CCW -> H back => Et UpWedge
            //   odd:  CA(1) up (90°), Et(2) down-right (330°), Me(3) down-left (210°) -> CW -> H front => Et DownHash
            let cg2 = scene.add_atom(SceneAtom::carbon(bx - dx, by + dy));
            let cg1 = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd1 = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let mut b_et = SceneBond::single(cb, cg1);
            b_et.stereo = if dir > 0.0 {
                BondStereo::UpWedge
            } else {
                BondStereo::DownHash
            };
            scene.add_bond(SceneBond::single(cb, cg2));
            scene.add_bond(b_et);
            scene.add_bond(SceneBond::single(cg1, cd1));
        }
        "Leu" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd1 = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let cd2 = scene.add_atom(SceneAtom::carbon(bx + 2.0 * dx, by));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd1));
            scene.add_bond(SceneBond::single(cg, cd2));
        }
        "Met" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let sd = scene.add_atom(SceneAtom::new("S", bx + dx, by + dy + dir));
            let ce = scene.add_atom(SceneAtom::carbon(bx + 2.0 * dx, by + 2.0 * dir));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, sd));
            scene.add_bond(SceneBond::single(sd, ce));
        }
        "Asp" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let od1 = scene.add_atom(SceneAtom::new("O", bx + dx, by + dy + dir));
            let od2 = scene.add_atom(SceneAtom::new("O", bx + 2.0 * dx, by));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::double(cg, od1));
            scene.add_bond(SceneBond::single(cg, od2));
        }
        "Asn" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let od1 = scene.add_atom(SceneAtom::new("O", bx + dx, by + dy + dir));
            let nd2 = scene.add_atom(SceneAtom::new("N", bx + 2.0 * dx, by));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::double(cg, od1));
            scene.add_bond(SceneBond::single(cg, nd2));
        }
        "Glu" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let oe1 = scene.add_atom(SceneAtom::new("O", bx + 2.0 * dx, by + 2.0 * dir));
            let oe2 = scene.add_atom(SceneAtom::new("O", bx, by + 2.0 * dir));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd));
            scene.add_bond(SceneBond::double(cd, oe1));
            scene.add_bond(SceneBond::single(cd, oe2));
        }
        "Gln" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let oe1 = scene.add_atom(SceneAtom::new("O", bx + 2.0 * dx, by + 2.0 * dir));
            let ne2 = scene.add_atom(SceneAtom::new("N", bx, by + 2.0 * dir));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd));
            scene.add_bond(SceneBond::double(cd, oe1));
            scene.add_bond(SceneBond::single(cd, ne2));
        }
        "Lys" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let ce = scene.add_atom(SceneAtom::carbon(bx + 2.0 * dx, by + 2.0 * dir));
            let nz = scene.add_atom(SceneAtom::new("N", bx + 2.0 * dx, by + 3.0 * dir));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd));
            scene.add_bond(SceneBond::single(cd, ce));
            scene.add_bond(SceneBond::single(ce, nz));
        }
        "Arg" => {
            let cg = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy));
            let cd = scene.add_atom(SceneAtom::carbon(bx + dx, by + dy + dir));
            let ne = scene.add_atom(SceneAtom::new("N", bx + 2.0 * dx, by + 2.0 * dir));
            let cz = scene.add_atom(SceneAtom::carbon(bx + 2.0 * dx, by + 3.0 * dir));
            let nh1 = scene.add_atom(SceneAtom::new("N", bx + 3.0 * dx, by + 3.5 * dir));
            let nh2 = scene.add_atom(SceneAtom::new("N", bx + dx, by + 3.5 * dir));
            scene.add_bond(SceneBond::single(cb, cg));
            scene.add_bond(SceneBond::single(cg, cd));
            scene.add_bond(SceneBond::single(cd, ne));
            scene.add_bond(SceneBond::single(ne, cz));
            scene.add_bond(SceneBond::double(cz, nh1));
            scene.add_bond(SceneBond::single(cz, nh2));
        }
        "Phe" | "Tyr" => {
            let ph = regular_polygon_scene(
                6,
                bx,
                by + 2.0 * dir,
                if dir > 0.0 { -PI * 0.5 } else { PI * 0.5 },
                true,
            );
            let base = scene.merge_at(&ph, 0.0, 0.0);
            scene.add_bond(SceneBond::single(cb, base));
            if code == "Tyr" {
                let para = base + 3;
                let px = scene.atoms[para].x;
                let py = scene.atoms[para].y;
                let oh = scene.add_atom(SceneAtom::new("O", px, py + dir));
                scene.add_bond(SceneBond::single(para, oh));
            }
        }
        "His" => {
            // 1H-imidazol-4-yl (C6H9N3O2 total for L-His), rotated so near ring atom 0 attaches to C-beta.
            let mut im = build_hetero_5(&[(1, "N"), (3, "N")], &[(0, 4), (1, 2)]);
            let cent = im.atom_centroid();
            let a0_raw = [im.atoms[0].x, im.atoms[0].y];
            let target_ang = if dir > 0.0 { -PI * 0.5 } else { PI * 0.5 };
            let rot = target_ang - (a0_raw[1] - cent[1]).atan2(a0_raw[0] - cent[0]);
            let (cs, sn) = (rot.cos(), rot.sin());
            for a in &mut im.atoms {
                let rx = a.x - cent[0];
                let ry = a.y - cent[1];
                a.x = rx * cs - ry * sn;
                a.y = rx * sn + ry * cs;
            }
            let a0 = [im.atoms[0].x, im.atoms[0].y];
            let base = scene.merge_at(&im, bx - a0[0], by + 1.0 * dir - a0[1]);
            scene.add_bond(SceneBond::single(cb, base));
        }
        "Trp" => {
            // 1H-indol-3-yl (C11H12N2O2 total for L-Trp), rotated so C3 points toward C-beta.
            let mut ind = build_indole();
            let cent = ind.atom_centroid();
            let c3_raw = [ind.atoms[8].x, ind.atoms[8].y];
            let target_ang = if dir > 0.0 { -PI * 0.5 } else { PI * 0.5 };
            let rot = target_ang - (c3_raw[1] - cent[1]).atan2(c3_raw[0] - cent[0]);
            let (cs, sn) = (rot.cos(), rot.sin());
            for a in &mut ind.atoms {
                let rx = a.x - cent[0];
                let ry = a.y - cent[1];
                a.x = rx * cs - ry * sn;
                a.y = rx * sn + ry * cs;
            }
            let c3 = [ind.atoms[8].x, ind.atoms[8].y];
            let base = scene.merge_at(&ind, bx - c3[0], by + 1.0 * dir - c3[1]);
            scene.add_bond(SceneBond::single(cb, base + 8));
        }
        _ => {}
    }
}

/// Build an extended zigzag peptide chain with exact unit backbone bond length (`1.000`)
/// and exact L-stereochemistry (`S`, Cys `R`, Gly achiral) at **every** residue position.
pub fn build_peptide_scene(residue_codes: &[&str]) -> RenderScene {
    let mut scene = RenderScene::new();
    let dx = 30.0f64.to_radians().cos();
    let mut x = 0.0;
    let mut prev_c: Option<usize> = None;

    for (i, raw_code) in residue_codes.iter().enumerate() {
        let dir = if i % 2 == 0 { 1.0 } else { -1.0 };
        let base_y = if i % 2 == 0 { 0.0 } else { 0.5 };
        let ca_y = if i % 2 == 0 { 0.5 } else { 0.0 };

        let n_idx = scene.add_atom(SceneAtom::new("N", x, base_y));
        if let Some(c_prev) = prev_c {
            scene.add_bond(SceneBond::single(c_prev, n_idx));
        }

        let ca_idx = scene.add_atom(SceneAtom::carbon(x + dx, ca_y));
        scene.add_bond(SceneBond::single(n_idx, ca_idx));

        if let Some(code) = normalize_amino_acid_code(raw_code) {
            add_sidechain(&mut scene, n_idx, ca_idx, dir, code, prev_c.is_some());
        } else {
            // Preserve unknown residue code visibly instead of silently defaulting to Ala.
            let label = raw_code.trim();
            let mut sc = SceneAtom::carbon(x + dx, ca_y + dir);
            sc.text = Some(if label.is_empty() {
                "Xaa".to_string()
            } else {
                label.to_string()
            });
            let sc_idx = scene.add_atom(sc);
            let mut ca_sc = SceneBond::single(ca_idx, sc_idx);
            ca_sc.stereo = if dir > 0.0 {
                BondStereo::UpWedge
            } else {
                BondStereo::DownHash
            };
            scene.add_bond(ca_sc);
        }

        let c_x = x + 2.0 * dx;
        let c_idx = scene.add_atom(SceneAtom::carbon(c_x, base_y));
        scene.add_bond(SceneBond::single(ca_idx, c_idx));

        let o_idx = scene.add_atom(SceneAtom::new("O", c_x, base_y - dir));
        scene.add_bond(SceneBond::double(c_idx, o_idx));

        prev_c = Some(c_idx);
        x = c_x + dx;
    }

    if let Some(c_last) = prev_c {
        let last_y = if residue_codes.len() % 2 == 1 {
            0.5
        } else {
            0.0
        };
        let oh = scene.add_atom(SceneAtom::new("O", x, last_y));
        scene.add_bond(SceneBond::single(c_last, oh));
    }

    scene
}
