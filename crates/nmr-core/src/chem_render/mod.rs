//! Clean-room 2D chemical structure rendering, typography, and export engine.
//!
//! # Provenance
//! Original clean-room Rust implementation conforming to open specifications:
//! - W3C Scalable Vector Graphics (SVG) 1.1 (Second Edition)
//! - ISO 32000-1:2008 (PDF 1.4 vector graphics and Base-14 Type1 fonts)
//! - ISO/IEC 15948:2004 (Portable Network Graphics / PNG, IEEE CRC-32, zlib/DEFLATE)
//! - Public journal typography guidelines (ACS 1996, RSC, JACS, Wiley, Angewandte, Nature)
//! - Spec 26 (`docs/specs/26-clean-room-2d-chem-engine.md`)

pub mod styles;
pub mod svg_pdf;
pub mod templates;

pub use styles::{
    char_advance_em, element_cpk_color, implicit_hydrogens, is_h_first_element, layout_atom_label,
    text_advance_pt, tokenize_chemical_formula, DocumentStyle, FormattedAtomLabel, JournalStyle,
    LabelDirection, LabelToken, PageSetup, RgbaColor, ScriptKind, HIGHLIGHT_PALETTE, INK_PALETTE,
};

pub use svg_pdf::{
    compile_scene_primitives, encode_rgba_png, expand_multiplet_lines_hz, flatten_path_commands,
    perceive_small_rings, render_scene_pdf, render_scene_png, render_scene_png_default,
    render_scene_ppm, render_scene_svg, ArrowKind, BondOrder, BondStereo, BracketStyle,
    CompiledScene, DoubleBondSide, OrbitalShading, OrbitalType, PathCmd, PushingArrowKind,
    RenderScene, SceneAtom, SceneBond, SceneBracket, SceneCurvedArrow, SceneOrbital,
    SceneReactionArrow, SceneRingFill, SceneSpectrum1D, SceneText, SceneTlcPlate, SpectrumSignal1D,
    TlcSpot, TlcSpotStyle, VectorPrimitive,
};

pub use templates::{
    build_peptide_scene, chair_sprout_vectors, fuse_polygon_on_bond, make_chair_cyclohexane_scene,
    normalize_amino_acid_code, parse_peptide_sequence, regular_polygon_scene,
    ChairAtomSproutAngles, ChairSproutVectors, StructureTemplate, TemplateCategory,
    TemplateLibrary,
};
