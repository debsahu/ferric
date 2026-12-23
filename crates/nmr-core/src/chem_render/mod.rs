//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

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
