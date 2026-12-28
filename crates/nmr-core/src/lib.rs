//! Clean-room NMR resonance assignment, raw FID & spectrum I/O, classical & neural peak picking,
//! sidechain assignment, 3D NOESY / torsion structure folding, NEF v1.1 interchange,
//! HTML/SVG quality reporting, HTTP job service, and clean-room 2D chemical structure,
//! reaction scheme & 1D NMR cheminformatics core.
//!
//! Provenance: Original implementation of `docs/specs/00-architecture.md` through
//! `docs/specs/26-clean-room-2d-chem-engine.md` from peer-reviewed literature and open
//! specifications.

/// Canonical SemVer release version inherited from `[workspace.package]` in `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod af_assign_priors;
pub mod af_concordance;
pub mod archive_io;
pub mod aromatic;
pub mod artsy_rdc;
pub mod assigned_peaks;
pub mod bayes_sa;
pub mod c13_detected;
pub mod ccr_relax;
pub mod cest;
pub mod chem_analyt;
pub mod chem_assign;
pub mod chem_mol;
pub mod chem_render;
pub mod classify;
pub mod cofold_bridge;
pub mod cpmg;
pub mod csp;
pub mod deconv_nd;
pub mod dihedrals;
pub mod domain_dock;
pub mod dossier_export;
pub mod dosy;
pub mod dynamics_detectors;
pub mod ensemble_bme;
pub mod evaluate;
pub mod evidence_graph;
pub mod evo_graph;
pub mod excited_state;
pub mod fid;
pub mod fidnet;
pub mod fig_pdf;
pub mod idp_propensity;
pub mod idp_solver;
pub mod joint_idp_solver;
pub mod kabsch_sander_ss;
pub mod lazy_model_loader;
pub mod legolas_shifts;
pub mod maxent_nus;
pub mod mcp;
pub mod metabolite_db;
pub mod metabolomics;
pub mod methyl_solver;
pub mod methyl_trosy;
pub mod modelfree;
pub mod multi_cest;
pub mod multiplet;
pub mod nef;
pub mod neural_picker;
pub mod nmr1d;
pub mod nmrstar;
pub mod noesy;
pub mod ops;
pub mod paramagnetic;
pub mod pcs_transfer;
pub mod peaks;
pub mod picker;
pub mod potenci;
pub mod priors;
pub mod process;
pub mod project;
pub mod pulprog;
pub mod qc;
pub mod qm_irrep;
pub mod qm_multiplet;
pub mod qm_whole_mol;
pub mod rdc;
pub mod reaction_monitor;
pub mod relax_fit;
pub mod relax_io;
pub mod report;
pub mod rng;
pub mod sequence;
pub mod service;
pub mod session;
pub mod sidechain;
pub mod simulate;
pub mod solver;
pub mod spectrum;
pub mod spinsystems;
pub mod starting_point_planner;
pub mod stereospec;
pub mod struct_shifts;
pub mod structure;
pub mod titration_2d;
pub mod topology;
pub mod torsion_db;
pub mod water;
pub mod workflow_dag;
pub mod xeasy_io;
pub mod zz_exchange;

pub use assigned_peaks::{
    assign_peaks_from_reference, assign_peaks_from_result, assign_peaks_from_solution,
    format_assigned_peaks_sparky, format_assigned_peaks_tsv, write_assigned_peaks_sparky_dir,
    write_assigned_peaks_tsv, AssignedPeak,
};

// ============================================================================
// Seamless Interoperability Bridges: `chem_mol` <-> `chem_analyt` <-> `chem_render`
// ============================================================================

impl From<&chem_mol::Molecule> for chem_analyt::AnalytMol {
    fn from(mol: &chem_mol::Molecule) -> Self {
        let mut work = mol.clone();
        if work.atoms.iter().any(|a| a.superatom_label.is_some()) {
            let _ = chem_mol::expand_abbreviations(&mut work);
        }

        let implicit_hs: Vec<u8> = (0..work.atoms.len())
            .map(|idx| work.implicit_hydrogens(idx))
            .collect();
        let orig_arom_bonds: Vec<bool> = work
            .bonds
            .iter()
            .map(|b| b.kind == chem_mol::BondKind::Aromatic)
            .collect();
        let _ = chem_mol::kekulize(&mut work);
        let arom = chem_mol::perceive_aromaticity(&work);
        let cip = chem_mol::perceive_cip(&work);

        let mut atoms = Vec::with_capacity(work.atoms.len());
        for (idx, a) in work.atoms.iter().enumerate() {
            let stereo_tag = match cip.atoms.get(&idx) {
                Some(chem_mol::CipAtomDescriptor::R | chem_mol::CipAtomDescriptor::PseudoR) => {
                    chem_analyt::AtomStereoTag::R
                }
                Some(chem_mol::CipAtomDescriptor::S | chem_mol::CipAtomDescriptor::PseudoS) => {
                    chem_analyt::AtomStereoTag::S
                }
                None => chem_analyt::AtomStereoTag::None,
            };
            let el = if a.z == 0 {
                "*".to_string()
            } else {
                chem_analyt::normalize_element_symbol(&a.symbol)
            };
            atoms.push(chem_analyt::AnalytAtom {
                element: el,
                isotope: a.isotope,
                formal_charge: a.formal_charge,
                implicit_h: Some(implicit_hs[idx]),
                x: a.x,
                y: a.y,
                stereo_tag,
                smiles_neighbor_order: Vec::new(),
            });
        }

        let mut bonds = Vec::with_capacity(work.bonds.len());
        for (bi, b) in work.bonds.iter().enumerate() {
            let is_arom = orig_arom_bonds.get(bi).copied().unwrap_or(false)
                || arom.aromatic_bonds.get(bi).copied().unwrap_or(false);
            let order = b.kind.order_u8();
            let stereo = match b.kind {
                chem_mol::BondKind::WedgeUp | chem_mol::BondKind::HollowWedge => {
                    chem_analyt::BondStereoTag::Up
                }
                chem_mol::BondKind::HashDown => chem_analyt::BondStereoTag::Down,
                chem_mol::BondKind::Wavy => chem_analyt::BondStereoTag::Either,
                chem_mol::BondKind::Double => {
                    if b.double_geometry == chem_mol::DoubleBondGeometry::Either {
                        chem_analyt::BondStereoTag::Either
                    } else {
                        // DoubleBondGeometry::Cis/Trans encodes orientation relative to
                        // arbitrary parser/layout reference atoms (`ref_a`, `ref_b`), whereas
                        // `BondStereoTag::Cis/Trans` denotes CIP (Z)/(E) descriptors.
                        match cip.bonds.get(&bi) {
                            Some(chem_mol::CipBondDescriptor::Z) => chem_analyt::BondStereoTag::Cis,
                            Some(chem_mol::CipBondDescriptor::E) => {
                                chem_analyt::BondStereoTag::Trans
                            }
                            None => chem_analyt::BondStereoTag::None,
                        }
                    }
                }
                _ => chem_analyt::BondStereoTag::None,
            };
            bonds.push(chem_analyt::AnalytBond {
                a: b.a,
                b: b.b,
                order,
                aromatic: is_arom,
                stereo,
            });
        }

        chem_analyt::AnalytMol {
            atoms,
            bonds,
            name: (!work.name.is_empty()).then(|| work.name.clone()),
        }
    }
}

impl From<chem_mol::Molecule> for chem_analyt::AnalytMol {
    fn from(mol: chem_mol::Molecule) -> Self {
        Self::from(&mol)
    }
}

impl From<&chem_mol::ChemDocument> for chem_analyt::AnalytMol {
    fn from(doc: &chem_mol::ChemDocument) -> Self {
        let merged = doc.merged_molecule();
        Self::from(&merged)
    }
}

impl From<&chem_mol::Molecule> for chem_render::RenderScene {
    fn from(mol: &chem_mol::Molecule) -> Self {
        let scale = chem_mol::ACS_BOND_LENGTH_ANGSTROM;
        let cip = chem_mol::perceive_cip(mol);
        let mut scene = chem_render::RenderScene::new();

        for (idx, a) in mol.atoms.iter().enumerate() {
            let rad_u8 = match a.radical {
                chem_mol::Radical::None => 0,
                chem_mol::Radical::Doublet => 1,
                chem_mol::Radical::Singlet | chem_mol::Radical::Triplet => 2,
            };
            let cip_label = cip.atoms.get(&idx).map(|d| format!("({})", d.as_str()));
            let label = if a.z == 0 && a.superatom_label.is_some() {
                "C".to_string()
            } else {
                a.symbol.clone()
            };
            scene.atoms.push(chem_render::SceneAtom {
                label,
                text: a.superatom_label.clone(),
                x: a.x / scale,
                y: a.y / scale,
                z: a.z_coord.unwrap_or(0.0) / scale,
                charge: a.formal_charge,
                radical: rad_u8,
                isotope: a.isotope,
                explicit_h: a.explicit_hydrogens,
                show_carbon: false,
                cip_label,
                lone_pairs: 0,
                color: None,
                highlight: None,
                multi_center_atoms: a.multi_center_atoms.clone(),
            });
        }

        for (bi, b) in mol.bonds.iter().enumerate() {
            let (order, stereo) = match b.kind {
                chem_mol::BondKind::Single => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::None,
                ),
                chem_mol::BondKind::Double => {
                    let st = if b.double_geometry == chem_mol::DoubleBondGeometry::Either {
                        chem_render::BondStereo::CrossedDouble
                    } else {
                        chem_render::BondStereo::None
                    };
                    (chem_render::BondOrder::Double, st)
                }
                chem_mol::BondKind::Triple => (
                    chem_render::BondOrder::Triple,
                    chem_render::BondStereo::None,
                ),
                chem_mol::BondKind::Aromatic => (
                    chem_render::BondOrder::Aromatic,
                    chem_render::BondStereo::None,
                ),
                chem_mol::BondKind::WedgeUp => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::UpWedge,
                ),
                chem_mol::BondKind::HashDown => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::DownHash,
                ),
                chem_mol::BondKind::HollowWedge => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::UpHollow,
                ),
                chem_mol::BondKind::Wavy => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::Wavy,
                ),
                chem_mol::BondKind::Bold => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::Bold,
                ),
                chem_mol::BondKind::Dashed | chem_mol::BondKind::Ionic => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::Dashed,
                ),
                chem_mol::BondKind::Dative => (
                    chem_render::BondOrder::Single,
                    chem_render::BondStereo::Dative,
                ),
                chem_mol::BondKind::Hydrogen => (
                    chem_render::BondOrder::HydrogenBond,
                    chem_render::BondStereo::Dashed,
                ),
            };
            let ez_label = cip.bonds.get(&bi).map(|d| format!("({})", d.as_str()));
            scene.bonds.push(chem_render::SceneBond {
                a: b.a,
                b: b.b,
                order,
                stereo,
                side: chem_render::DoubleBondSide::Auto,
                ez_label,
                color: None,
                highlight: None,
            });
        }

        scene
    }
}

impl From<&chem_render::RenderScene> for chem_mol::Molecule {
    fn from(scene: &chem_render::RenderScene) -> Self {
        let scale = chem_mol::ACS_BOND_LENGTH_ANGSTROM;
        let mut mol = chem_mol::Molecule::new();

        for sa in &scene.atoms {
            let mut atom = if let Some(group_txt) = &sa.text {
                chem_mol::Atom::new_superatom(group_txt)
            } else if !sa.multi_center_atoms.is_empty() {
                let mut mc = chem_mol::Atom::new("*");
                mc.multi_center_atoms = sa.multi_center_atoms.clone();
                mc
            } else {
                chem_mol::Atom::new(&sa.label)
            };
            atom.x = sa.x * scale;
            atom.y = sa.y * scale;
            if sa.z.abs() > 1e-9 {
                atom.z_coord = Some(sa.z * scale);
            }
            atom.formal_charge = sa.charge;
            atom.radical = match sa.radical {
                0 => chem_mol::Radical::None,
                1 => chem_mol::Radical::Doublet,
                _ => chem_mol::Radical::Triplet,
            };
            atom.isotope = sa.isotope;
            atom.explicit_hydrogens = sa.explicit_h;
            mol.atoms.push(atom);
        }

        for sb in &scene.bonds {
            let (kind, double_geometry) = match (sb.order, sb.stereo) {
                (chem_render::BondOrder::HydrogenBond, _) => (
                    chem_mol::BondKind::Hydrogen,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Double, chem_render::BondStereo::CrossedDouble) => (
                    chem_mol::BondKind::Double,
                    chem_mol::DoubleBondGeometry::Either,
                ),
                (chem_render::BondOrder::Double, _) => (
                    chem_mol::BondKind::Double,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Triple | chem_render::BondOrder::Quadruple, _) => (
                    chem_mol::BondKind::Triple,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Aromatic, _) => (
                    chem_mol::BondKind::Aromatic,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, chem_render::BondStereo::UpWedge) => (
                    chem_mol::BondKind::WedgeUp,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, chem_render::BondStereo::DownHash) => (
                    chem_mol::BondKind::HashDown,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, chem_render::BondStereo::UpHollow) => (
                    chem_mol::BondKind::HollowWedge,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, chem_render::BondStereo::Wavy) => {
                    (chem_mol::BondKind::Wavy, chem_mol::DoubleBondGeometry::Auto)
                }
                (chem_render::BondOrder::Single, chem_render::BondStereo::Dative) => (
                    chem_mol::BondKind::Dative,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, chem_render::BondStereo::Bold) => {
                    (chem_mol::BondKind::Bold, chem_mol::DoubleBondGeometry::Auto)
                }
                (chem_render::BondOrder::Single, chem_render::BondStereo::Dashed) => (
                    chem_mol::BondKind::Dashed,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
                (chem_render::BondOrder::Single, _) => (
                    chem_mol::BondKind::Single,
                    chem_mol::DoubleBondGeometry::Auto,
                ),
            };
            mol.bonds.push(chem_mol::Bond {
                a: sb.a,
                b: sb.b,
                kind,
                double_geometry,
            });
        }

        mol
    }
}

impl From<&chem_mol::ChemDocument> for chem_render::RenderScene {
    fn from(doc: &chem_mol::ChemDocument) -> Self {
        let scale = chem_mol::ACS_BOND_LENGTH_ANGSTROM;
        let merged = doc.merged_molecule();
        let mut scene = chem_render::RenderScene::from(&merged);

        for arr in &doc.reaction_arrows {
            let kind = match arr.kind {
                chem_mol::ReactionArrowKind::Solid => chem_render::ArrowKind::Solid,
                chem_mol::ReactionArrowKind::Equilibrium => chem_render::ArrowKind::Equilibrium,
                chem_mol::ReactionArrowKind::UnbalancedEquilibrium => {
                    chem_render::ArrowKind::UnbalancedEquilibrium
                }
                chem_mol::ReactionArrowKind::Resonance => chem_render::ArrowKind::Resonance,
                chem_mol::ReactionArrowKind::Retrosynthetic => {
                    chem_render::ArrowKind::Retrosynthetic
                }
                chem_mol::ReactionArrowKind::NoGoCross | chem_mol::ReactionArrowKind::NoGoHash => {
                    chem_render::ArrowKind::NoGo
                }
                chem_mol::ReactionArrowKind::Dashed => chem_render::ArrowKind::Dashed,
            };
            scene.reaction_arrows.push(chem_render::SceneReactionArrow {
                from: [arr.tail.0 / scale, arr.tail.1 / scale],
                to: [arr.head.0 / scale, arr.head.1 / scale],
                kind,
                above_text: arr.above_text.clone(),
                below_text: arr.below_text.clone(),
                color: None,
            });
        }

        for ca in &doc.curved_arrows {
            let s = [ca.start.0 / scale, ca.start.1 / scale];
            let c = [ca.control.0 / scale, ca.control.1 / scale];
            let e = [ca.end.0 / scale, ca.end.1 / scale];
            let ctrl1 = [
                s[0] + (2.0 / 3.0) * (c[0] - s[0]),
                s[1] + (2.0 / 3.0) * (c[1] - s[1]),
            ];
            let ctrl2 = [
                e[0] + (2.0 / 3.0) * (c[0] - e[0]),
                e[1] + (2.0 / 3.0) * (c[1] - e[1]),
            ];
            let kind = if ca.electrons == 1 {
                chem_render::PushingArrowKind::FishhookOneElectron
            } else {
                chem_render::PushingArrowKind::FullTwoElectron
            };
            scene.curved_arrows.push(chem_render::SceneCurvedArrow {
                start: s,
                ctrl1,
                ctrl2,
                end: e,
                kind,
                fishhook_left: true,
                dashed: false,
                color: None,
            });
        }

        for br in &doc.brackets {
            let style = match br.style {
                chem_mol::BracketStyle::Square => chem_render::BracketStyle::Square,
                chem_mol::BracketStyle::Round => chem_render::BracketStyle::Parenthesis,
                chem_mol::BracketStyle::Brace => chem_render::BracketStyle::CurlyBrace,
            };
            scene.brackets.push(chem_render::SceneBracket {
                min: [br.bounds.0 / scale, br.bounds.1 / scale],
                max: [br.bounds.2 / scale, br.bounds.3 / scale],
                style,
                subscript: (!br.subscript.is_empty()).then(|| br.subscript.clone()),
                superscript: br.superscript.clone(),
                color: None,
            });
        }

        for orb in &doc.orbitals {
            let cx = orb.center.0 / scale;
            let cy = orb.center.1 / scale;
            let ex = orb.axis_end.0 / scale;
            let ey = orb.axis_end.1 / scale;
            let dx = ex - cx;
            let dy = ey - cy;
            let size_mol = dx.hypot(dy).max(0.5);
            let angle_deg = dy.atan2(dx).to_degrees();
            let orbital_type = match orb.kind {
                chem_mol::OrbitalKind::S => chem_render::OrbitalType::S,
                chem_mol::OrbitalKind::P => chem_render::OrbitalType::P,
                chem_mol::OrbitalKind::Sp3 => chem_render::OrbitalType::HybridSp3,
                chem_mol::OrbitalKind::Dz2 => chem_render::OrbitalType::Dz2,
                chem_mol::OrbitalKind::Dxy => chem_render::OrbitalType::DClover,
            };
            let shading = match orb.phase {
                chem_mol::OrbitalPhase::FilledPlus => chem_render::OrbitalShading::ShadedAndOpen,
                chem_mol::OrbitalPhase::ShadedMinus => {
                    chem_render::OrbitalShading::DualPhaseColored
                }
                chem_mol::OrbitalPhase::Hollow => chem_render::OrbitalShading::OutlineOnly,
            };
            scene.orbitals.push(chem_render::SceneOrbital {
                center: [cx, cy],
                size_mol,
                angle_deg,
                orbital_type,
                shading,
                color: None,
            });
        }

        for tlc in &doc.tlc_plates {
            let min_x = tlc.bounds.0 / scale;
            let min_y = tlc.bounds.1 / scale;
            let max_x = tlc.bounds.2 / scale;
            let max_y = tlc.bounds.3 / scale;
            let spots = tlc
                .spots
                .iter()
                .map(|sp| chem_render::TlcSpot {
                    lane: sp.lane,
                    rf: sp.rf,
                    radius_mol: 0.18,
                    tailing: 1.0,
                    style: match sp.style {
                        chem_mol::TlcSpotStyle::Solid => chem_render::TlcSpotStyle::Solid,
                        chem_mol::TlcSpotStyle::Hollow => chem_render::TlcSpotStyle::Hollow,
                        chem_mol::TlcSpotStyle::Shaded => chem_render::TlcSpotStyle::Faint,
                        chem_mol::TlcSpotStyle::UvActive => chem_render::TlcSpotStyle::UvActive,
                    },
                    label: sp.label.clone(),
                    color: None,
                })
                .collect();
            scene.tlc_plates.push(chem_render::SceneTlcPlate {
                origin: [min_x, min_y],
                width_mol: (max_x - min_x).max(1.0),
                height_mol: (max_y - min_y).max(2.0),
                lane_labels: tlc.lane_labels.clone(),
                baseline_frac: tlc.origin_fraction,
                solvent_front_frac: (1.0 - tlc.solvent_front_fraction).clamp(0.5, 0.95),
                show_rf_scale: true,
                spots,
            });
        }

        for tb in &doc.text_boxes {
            let bold = tb.spans.iter().any(|s| s.bold);
            let italic = tb.spans.iter().any(|s| s.italic);
            let font_size_pt = tb.spans.iter().find_map(|s| s.font_size_pt);
            scene.texts.push(chem_render::SceneText {
                pos: [tb.position.0 / scale, tb.position.1 / scale],
                text: tb.plain_text(),
                font_size_pt,
                bold,
                italic,
                centered: false,
                color: None,
            });
        }

        scene
    }
}

impl From<&chem_render::RenderScene> for chem_mol::ChemDocument {
    fn from(scene: &chem_render::RenderScene) -> Self {
        let scale = chem_mol::ACS_BOND_LENGTH_ANGSTROM;
        let merged = chem_mol::Molecule::from(scene);
        let molecules = if merged.atoms.is_empty() {
            Vec::new()
        } else {
            merged.split_fragments()
        };

        let reaction_arrows = scene
            .reaction_arrows
            .iter()
            .map(|a| chem_mol::ReactionArrow {
                kind: match a.kind {
                    chem_render::ArrowKind::Solid => chem_mol::ReactionArrowKind::Solid,
                    chem_render::ArrowKind::Equilibrium => chem_mol::ReactionArrowKind::Equilibrium,
                    chem_render::ArrowKind::UnbalancedEquilibrium => {
                        chem_mol::ReactionArrowKind::UnbalancedEquilibrium
                    }
                    chem_render::ArrowKind::Resonance => chem_mol::ReactionArrowKind::Resonance,
                    chem_render::ArrowKind::Retrosynthetic => {
                        chem_mol::ReactionArrowKind::Retrosynthetic
                    }
                    chem_render::ArrowKind::NoGo => chem_mol::ReactionArrowKind::NoGoCross,
                    chem_render::ArrowKind::Dashed => chem_mol::ReactionArrowKind::Dashed,
                },
                tail: (a.from[0] * scale, a.from[1] * scale),
                head: (a.to[0] * scale, a.to[1] * scale),
                above_text: a.above_text.clone(),
                below_text: a.below_text.clone(),
            })
            .collect();

        let curved_arrows = scene
            .curved_arrows
            .iter()
            .map(|ca| {
                let ctrl_mid_x = 0.5 * (ca.ctrl1[0] + ca.ctrl2[0]) * scale;
                let ctrl_mid_y = 0.5 * (ca.ctrl1[1] + ca.ctrl2[1]) * scale;
                chem_mol::CurvedArrow {
                    electrons: match ca.kind {
                        chem_render::PushingArrowKind::FishhookOneElectron => 1,
                        chem_render::PushingArrowKind::FullTwoElectron => 2,
                    },
                    start: (ca.start[0] * scale, ca.start[1] * scale),
                    control: (ctrl_mid_x, ctrl_mid_y),
                    end: (ca.end[0] * scale, ca.end[1] * scale),
                    source_anchor: None,
                    target_anchor: None,
                }
            })
            .collect();

        let brackets = scene
            .brackets
            .iter()
            .map(|b| chem_mol::Bracket {
                style: match b.style {
                    chem_render::BracketStyle::Square => chem_mol::BracketStyle::Square,
                    chem_render::BracketStyle::Parenthesis => chem_mol::BracketStyle::Round,
                    chem_render::BracketStyle::CurlyBrace => chem_mol::BracketStyle::Brace,
                },
                usage: chem_mol::BracketUsage::Sru,
                bounds: (
                    b.min[0] * scale,
                    b.min[1] * scale,
                    b.max[0] * scale,
                    b.max[1] * scale,
                ),
                subscript: b.subscript.clone().unwrap_or_default(),
                superscript: b.superscript.clone(),
                enclosed_atoms: Vec::new(),
            })
            .collect();

        let orbitals = scene
            .orbitals
            .iter()
            .map(|o| {
                let rad = o.angle_deg.to_radians();
                let cx = o.center[0] * scale;
                let cy = o.center[1] * scale;
                let r = o.size_mol * scale;
                chem_mol::Orbital {
                    kind: match o.orbital_type {
                        chem_render::OrbitalType::S => chem_mol::OrbitalKind::S,
                        chem_render::OrbitalType::P => chem_mol::OrbitalKind::P,
                        chem_render::OrbitalType::HybridSp3 => chem_mol::OrbitalKind::Sp3,
                        chem_render::OrbitalType::Dz2 => chem_mol::OrbitalKind::Dz2,
                        chem_render::OrbitalType::DClover => chem_mol::OrbitalKind::Dxy,
                    },
                    phase: match o.shading {
                        chem_render::OrbitalShading::ShadedAndOpen => {
                            chem_mol::OrbitalPhase::FilledPlus
                        }
                        chem_render::OrbitalShading::DualPhaseColored => {
                            chem_mol::OrbitalPhase::ShadedMinus
                        }
                        chem_render::OrbitalShading::OutlineOnly => chem_mol::OrbitalPhase::Hollow,
                    },
                    center: (cx, cy),
                    axis_end: (cx + r * rad.cos(), cy + r * rad.sin()),
                    atom_anchor: None,
                }
            })
            .collect();

        let tlc_plates = scene
            .tlc_plates
            .iter()
            .map(|p| {
                let min_x = p.origin[0] * scale;
                let min_y = p.origin[1] * scale;
                let max_x = (p.origin[0] + p.width_mol) * scale;
                let max_y = (p.origin[1] + p.height_mol) * scale;
                chem_mol::TlcPlate {
                    bounds: (min_x, min_y, max_x, max_y),
                    origin_fraction: p.baseline_frac,
                    solvent_front_fraction: (1.0 - p.solvent_front_frac).clamp(0.05, 0.5),
                    lane_labels: p.lane_labels.clone(),
                    spots: p
                        .spots
                        .iter()
                        .map(|sp| chem_mol::TlcSpot {
                            lane: sp.lane,
                            rf: sp.rf,
                            style: match sp.style {
                                chem_render::TlcSpotStyle::Solid => chem_mol::TlcSpotStyle::Solid,
                                chem_render::TlcSpotStyle::Hollow => chem_mol::TlcSpotStyle::Hollow,
                                chem_render::TlcSpotStyle::UvActive => {
                                    chem_mol::TlcSpotStyle::UvActive
                                }
                                chem_render::TlcSpotStyle::Faint => chem_mol::TlcSpotStyle::Shaded,
                            },
                            label: sp.label.clone(),
                        })
                        .collect(),
                }
            })
            .collect();

        let text_boxes = scene
            .texts
            .iter()
            .map(|t| chem_mol::RichTextBox {
                position: (t.pos[0] * scale, t.pos[1] * scale),
                spans: vec![chem_mol::TextSpan {
                    text: t.text.clone(),
                    bold: t.bold,
                    italic: t.italic,
                    subscript: false,
                    superscript: false,
                    font_size_pt: t.font_size_pt,
                    color_rgb: None,
                }],
            })
            .collect();

        chem_mol::ChemDocument {
            title: String::new(),
            molecules,
            reaction_arrows,
            curved_arrows,
            brackets,
            orbitals,
            tlc_plates,
            text_boxes,
            shapes: Vec::new(),
        }
    }
}
