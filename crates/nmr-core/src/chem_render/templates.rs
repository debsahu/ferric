//! Built-in 2D chemical structure templates, polygon builders, and peptide generator.
//!
//! # Provenance
//! Original clean-room Rust implementation based on standard geometric ring
//! construction, chair cyclohexane conformational conventions, and IUPAC
//! 1-letter/3-letter proteinogenic amino acid codes.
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

impl TemplateLibrary {
    pub fn builtin() -> Self {
        let mut templates = Vec::new();

        // --- Rings ---
        for (id, name, n, alt_double, kw) in [
            (
                "cyclopropane",
                "Cyclopropane",
                3usize,
                false,
                vec!["ring", "3-membered", "c3"],
            ),
            (
                "cyclobutane",
                "Cyclobutane",
                4,
                false,
                vec!["ring", "4-membered", "c4"],
            ),
            (
                "cyclopentane",
                "Cyclopentane",
                5,
                false,
                vec!["ring", "5-membered", "c5"],
            ),
            (
                "cyclohexane",
                "Cyclohexane",
                6,
                false,
                vec!["ring", "6-membered", "c6"],
            ),
            (
                "cycloheptane",
                "Cycloheptane",
                7,
                false,
                vec!["ring", "7-membered", "c7"],
            ),
            (
                "cyclooctane",
                "Cyclooctane",
                8,
                false,
                vec!["ring", "8-membered", "c8"],
            ),
            (
                "benzene",
                "Benzene",
                6,
                true,
                vec!["aromatic", "phenyl", "aryl", "c6h6"],
            ),
        ] {
            let start = PI * 0.5;
            templates.push(StructureTemplate {
                id: id.to_string(),
                name: name.to_string(),
                category: TemplateCategory::Rings,
                keywords: kw.into_iter().map(str::to_string).collect(),
                scene: regular_polygon_scene(n, 0.0, 0.0, start, alt_double),
                chair_sprouts: Vec::new(),
            });
        }

        // Naphthalene
        {
            let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
            fuse_polygon_on_bond(&mut s, 0, 6, false);
            if s.bonds.len() >= 11 {
                s.bonds[7].order = BondOrder::Double;
                s.bonds[9].order = BondOrder::Double;
            }
            templates.push(StructureTemplate {
                id: "naphthalene".to_string(),
                name: "Naphthalene".to_string(),
                category: TemplateCategory::Rings,
                keywords: vec!["aromatic", "pah", "bicyclic", "fused"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // Anthracene
        {
            let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
            fuse_polygon_on_bond(&mut s, 0, 6, false);
            fuse_polygon_on_bond(&mut s, 3, 6, false);
            if s.bonds.len() >= 16 {
                s.bonds[12].order = BondOrder::Double;
                s.bonds[14].order = BondOrder::Double;
            }
            templates.push(StructureTemplate {
                id: "anthracene".to_string(),
                name: "Anthracene".to_string(),
                category: TemplateCategory::Rings,
                keywords: vec!["aromatic", "pah", "tricyclic", "fused"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // --- Heterocycles ---
        let mut add_hetero_6 =
            |id: &str, name: &str, heteroatoms: &[(usize, &str)], kw: &[&str]| {
                let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
                for &(idx, sym) in heteroatoms {
                    s.atoms[idx].label = sym.to_string();
                }
                templates.push(StructureTemplate {
                    id: id.to_string(),
                    name: name.to_string(),
                    category: TemplateCategory::Heterocycles,
                    keywords: kw.iter().map(|k| (*k).to_string()).collect(),
                    scene: s,
                    chair_sprouts: Vec::new(),
                });
            };
        add_hetero_6(
            "pyridine",
            "Pyridine",
            &[(3, "N")],
            &["heterocycle", "aromatic", "n", "base"],
        );
        add_hetero_6(
            "pyrimidine",
            "Pyrimidine",
            &[(2, "N"), (4, "N")],
            &["heterocycle", "aromatic", "nucleobase", "n"],
        );
        add_hetero_6(
            "pyrazine",
            "Pyrazine",
            &[(0, "N"), (3, "N")],
            &["heterocycle", "aromatic", "n"],
        );

        let mut add_hetero_5 =
            |id: &str, name: &str, heteroatoms: &[(usize, &str)], kw: &[&str]| {
                let mut s = regular_polygon_scene(5, 0.0, 0.0, PI * 0.5, false);
                for &(idx, sym) in heteroatoms {
                    s.atoms[idx].label = sym.to_string();
                }
                s.bonds[1].order = BondOrder::Double;
                s.bonds[3].order = BondOrder::Double;
                templates.push(StructureTemplate {
                    id: id.to_string(),
                    name: name.to_string(),
                    category: TemplateCategory::Heterocycles,
                    keywords: kw.iter().map(|k| (*k).to_string()).collect(),
                    scene: s,
                    chair_sprouts: Vec::new(),
                });
            };
        add_hetero_5(
            "pyrrole",
            "Pyrrole",
            &[(0, "N")],
            &["heterocycle", "aromatic", "5-membered", "n"],
        );
        add_hetero_5(
            "furan",
            "Furan",
            &[(0, "O")],
            &["heterocycle", "aromatic", "5-membered", "o"],
        );
        add_hetero_5(
            "thiophene",
            "Thiophene",
            &[(0, "S")],
            &["heterocycle", "aromatic", "5-membered", "s"],
        );
        add_hetero_5(
            "imidazole",
            "Imidazole",
            &[(0, "N"), (2, "N")],
            &["heterocycle", "aromatic", "5-membered", "his"],
        );
        add_hetero_5(
            "pyrazole",
            "Pyrazole",
            &[(0, "N"), (1, "N")],
            &["heterocycle", "aromatic", "5-membered", "n"],
        );

        // Indole
        {
            let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
            let added = fuse_polygon_on_bond(&mut s, 0, 5, false);
            if let Some(&n_idx) = added.first() {
                s.atoms[n_idx].label = "N".to_string();
            }
            if added.len() >= 3 {
                for b in &mut s.bonds {
                    if (b.a == added[1] && b.b == added[2]) || (b.a == added[2] && b.b == added[1])
                    {
                        b.order = BondOrder::Double;
                    }
                }
            }
            templates.push(StructureTemplate {
                id: "indole".to_string(),
                name: "Indole".to_string(),
                category: TemplateCategory::Heterocycles,
                keywords: vec!["heterocycle", "aromatic", "fused", "trp"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // --- Conformers & Bicyclics ---
        for (id, name, flip) in [
            ("chair-cyclohexane", "Chair Cyclohexane", false),
            (
                "chair-cyclohexane-flip",
                "Chair Cyclohexane (Flipped)",
                true,
            ),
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

        // Norbornane
        {
            let mut s = RenderScene::new();
            let coords = [
                (-1.0, 0.0),
                (-0.4, -0.7),
                (0.6, -0.7),
                (1.0, 0.0),
                (0.4, 0.55),
                (-0.4, 0.55),
                (0.0, 0.85),
            ];
            for (x, y) in coords {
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
            templates.push(StructureTemplate {
                id: "norbornane".to_string(),
                name: "Norbornane".to_string(),
                category: TemplateCategory::ConformersAndBicyclics,
                keywords: vec!["bicyclic", "bridged", "bicyclo[2.2.1]heptane"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // Decalin
        {
            let mut s = make_chair_cyclohexane_scene(false);
            fuse_polygon_on_bond(&mut s, 2, 6, false);
            templates.push(StructureTemplate {
                id: "decalin".to_string(),
                name: "Decalin".to_string(),
                category: TemplateCategory::ConformersAndBicyclics,
                keywords: vec!["bicyclic", "fused", "decalin"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // --- Biomolecules ---
        templates.push(StructureTemplate {
            id: "l-alanine".to_string(),
            name: "L-Alanine".to_string(),
            category: TemplateCategory::Biomolecules,
            keywords: vec!["amino acid", "ala", "peptide", "chiral"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            scene: build_peptide_scene(&["Ala"]),
            chair_sprouts: Vec::new(),
        });
        templates.push(StructureTemplate {
            id: "tripeptide-gav".to_string(),
            name: "Gly-Ala-Val Tripeptide".to_string(),
            category: TemplateCategory::Biomolecules,
            keywords: vec!["peptide", "protein", "backbone", "gly", "ala", "val"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            scene: build_peptide_scene(&["Gly", "Ala", "Val"]),
            chair_sprouts: Vec::new(),
        });
        // Beta-D-Glucose (pyranose Haworth-style chair)
        {
            let mut s = make_chair_cyclohexane_scene(false);
            s.atoms[0].label = "O".to_string();
            for (idx, sym) in [(1, "O"), (2, "O"), (3, "O"), (4, "O")] {
                if let Some(sv) = chair_sprout_vectors(&s, idx) {
                    let p = s.atoms[idx].x;
                    let q = s.atoms[idx].y;
                    let oh = s.add_atom(SceneAtom::new(
                        sym,
                        p + sv.equatorial[0],
                        q + sv.equatorial[1],
                    ));
                    s.add_bond(SceneBond::single(idx, oh));
                }
            }
            if let Some(sv) = chair_sprout_vectors(&s, 5) {
                let c6 = s.add_atom(SceneAtom::carbon(
                    s.atoms[5].x + sv.equatorial[0],
                    s.atoms[5].y + sv.equatorial[1],
                ));
                s.add_bond(SceneBond::single(5, c6));
                let oh6 = s.add_atom(SceneAtom::new(
                    "O",
                    s.atoms[c6].x + 0.866,
                    s.atoms[c6].y + 0.5,
                ));
                s.add_bond(SceneBond::single(c6, oh6));
            }
            templates.push(StructureTemplate {
                id: "beta-d-glucose".to_string(),
                name: "Beta-D-Glucose".to_string(),
                category: TemplateCategory::Biomolecules,
                keywords: vec!["sugar", "carbohydrate", "pyranose", "glucose"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // --- Organometallics & Labware ---
        // Ferrocene
        {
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
            templates.push(StructureTemplate {
                id: "ferrocene".to_string(),
                name: "Ferrocene".to_string(),
                category: TemplateCategory::OrganometallicsAndLabware,
                keywords: vec!["organometallic", "sandwich", "fe", "cp", "metallocene"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // Square-planar Pd(II) catalyst core
        {
            let mut s = RenderScene::new();
            let pd = s.add_atom(SceneAtom::new("Pd", 0.0, 0.0));
            for (sym, dx, dy) in [
                ("Cl", -1.1, 0.0),
                ("Cl", 1.1, 0.0),
                ("P", 0.0, 1.1),
                ("P", 0.0, -1.1),
            ] {
                let l = s.add_atom(SceneAtom::new(sym, dx, dy));
                s.add_bond(SceneBond::dative(l, pd));
            }
            templates.push(StructureTemplate {
                id: "pd-square-planar".to_string(),
                name: "Pd(II) Square-Planar Complex".to_string(),
                category: TemplateCategory::OrganometallicsAndLabware,
                keywords: vec!["organometallic", "palladium", "catalyst", "coordination"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // TLC Plate labware template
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
            templates.push(StructureTemplate {
                id: "tlc-plate".to_string(),
                name: "TLC Plate".to_string(),
                category: TemplateCategory::OrganometallicsAndLabware,
                keywords: vec!["labware", "tlc", "chromatography", "rf"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

        // p-Orbital
        {
            let mut s = RenderScene::new();
            s.orbitals.push(SceneOrbital {
                center: [0.0, 0.0],
                size_mol: 1.5,
                angle_deg: 90.0,
                orbital_type: OrbitalType::P,
                shading: OrbitalShading::ShadedAndOpen,
                color: None,
            });
            templates.push(StructureTemplate {
                id: "p-orbital".to_string(),
                name: "p Orbital".to_string(),
                category: TemplateCategory::OrganometallicsAndLabware,
                keywords: vec!["orbital", "mo", "bonding", "lobe"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                scene: s,
                chair_sprouts: Vec::new(),
            });
        }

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
        let a = start_angle_rad + i as f64 * step;
        scene.add_atom(SceneAtom::carbon(
            cx + radius * a.cos(),
            cy + radius * a.sin(),
        ));
    }
    for i in 0..n {
        let order = if alternating_double && n >= 4 && i % 2 == 0 {
            BondOrder::Double
        } else {
            BondOrder::Single
        };
        scene.add_bond(SceneBond::new(i, (i + 1) % n, order));
    }
    scene
}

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
    // Step from b around the far side back to a.
    let step = if delta > 0.0 {
        -2.0 * PI / m as f64
    } else {
        2.0 * PI / m as f64
    };

    let order = if aromatic {
        BondOrder::Aromatic
    } else {
        BondOrder::Single
    };
    let mut added = Vec::with_capacity(m - 2);
    let mut prev = b_idx;
    for k in 1..(m - 1) {
        let ang = ang_b + k as f64 * step;
        let idx = scene.add_atom(SceneAtom::carbon(
            cx + radius * ang.cos(),
            cy + radius * ang.sin(),
        ));
        scene.add_bond(SceneBond::new(prev, idx, order));
        added.push(idx);
        prev = idx;
    }
    scene.add_bond(SceneBond::new(prev, a_idx, order));
    added
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChairSproutVectors {
    pub axial: [f64; 2],
    pub equatorial: [f64; 2],
    pub next_recommended: [f64; 2],
}

pub fn make_chair_cyclohexane_scene(flip: bool) -> RenderScene {
    let mut scene = RenderScene::new();
    let mut coords = [
        (-1.12, -0.18), // C0 left-mid (down)
        (-0.42, 0.34),  // C1 back-left (up)
        (0.56, 0.22),   // C2 back-right (down)
        (1.12, -0.18),  // C3 right-mid (up)
        (0.42, -0.68),  // C4 front-right (down)
        (-0.56, -0.56), // C5 front-left (up)
    ];
    if flip {
        for p in &mut coords {
            p.1 = -p.1 - 0.34;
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
    let centroid = scene.atom_centroid();
    let avg_ny = neighbors.iter().map(|&n| scene.atoms[n].y).sum::<f64>() / neighbors.len() as f64;
    let is_up = atom.y >= avg_ny;

    let axial = if is_up { [0.0, 1.0] } else { [0.0, -1.0] };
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
    Some(ChairSproutVectors {
        axial,
        equatorial,
        next_recommended: equatorial,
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
                    normalize_amino_acid_code(t)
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

pub fn build_peptide_scene(residue_codes: &[&str]) -> RenderScene {
    let mut scene = RenderScene::new();
    let cos30 = 30.0f64.to_radians().cos();
    let sin30 = 30.0f64.to_radians().sin();

    let mut x = 0.0;
    let mut prev_c: Option<usize> = None;

    for (i, raw_code) in residue_codes.iter().enumerate() {
        let code = normalize_amino_acid_code(raw_code).unwrap_or("Ala");
        let n_idx = scene.add_atom(SceneAtom::new("N", x, 0.0));
        if let Some(c_prev) = prev_c {
            scene.add_bond(SceneBond::single(c_prev, n_idx));
        }

        let ca_x = x + cos30;
        let ca_y = sin30;
        let ca_idx = scene.add_atom(SceneAtom::carbon(ca_x, ca_y));
        scene.add_bond(SceneBond::single(n_idx, ca_idx));

        // Sidechain for non-glycine residues
        if code != "Gly" {
            let sc_y = ca_y + 1.0;
            let mut sc = SceneAtom::carbon(ca_x, sc_y);
            sc.text = match code {
                "Ala" => None,
                "Ser" => Some("CH2OH".into()),
                "Cys" => Some("CH2SH".into()),
                "Thr" => Some("CH(OH)CH3".into()),
                "Val" => Some("iPr".into()),
                "Leu" => Some("iBu".into()),
                "Ile" => Some("sBu".into()),
                "Asp" => Some("CH2CO2H".into()),
                "Glu" => Some("CH2CH2CO2H".into()),
                "Asn" => Some("CH2CONH2".into()),
                "Gln" => Some("CH2CH2CONH2".into()),
                "Lys" => Some("(CH2)4NH2".into()),
                "Arg" => Some("(CH2)3NHC(NH)NH2".into()),
                "Phe" => Some("Bn".into()),
                "Tyr" => Some("CH2C6H4OH".into()),
                "Met" => Some("CH2CH2SCH3".into()),
                "His" => Some("CH2Im".into()),
                "Trp" => Some("CH2Ind".into()),
                "Pro" => Some("Pro".into()),
                _ => Some("R".into()),
            };
            let sc_idx = scene.add_atom(sc);
            let mut sc_bond = SceneBond::wedge(ca_idx, sc_idx);
            if i % 2 == 1 {
                sc_bond.stereo = BondStereo::DownHash;
            }
            scene.add_bond(sc_bond);
        }

        let c_x = ca_x + cos30;
        let c_y = 0.0;
        let c_idx = scene.add_atom(SceneAtom::carbon(c_x, c_y));
        scene.add_bond(SceneBond::single(ca_idx, c_idx));

        let o_idx = scene.add_atom(SceneAtom::new("O", c_x, -1.0));
        scene.add_bond(SceneBond::double(c_idx, o_idx));

        prev_c = Some(c_idx);
        x = c_x + cos30;
    }

    if let Some(c_last) = prev_c {
        let oh = scene.add_atom(SceneAtom::new("O", x, sin30));
        scene.add_bond(SceneBond::single(c_last, oh));
    }

    scene
}
