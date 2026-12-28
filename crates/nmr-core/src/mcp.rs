//! Clean-room Model Context Protocol (`MCP`) JSON-RPC 2.0 server engine, workspace path
//! sandboxing, `ReadOnly` / `ReadWrite` permission guardrails, multimodal `image/png` helpers,
//! guided spectroscopist prompt workflows, and client configuration generator (`T15.1` & `T15.3`).
//!
//! Provenance: Clean-room original implementation of `docs/specs/18-mcp-server-and-bridge.md`
//! from public open specifications and peer-reviewed NMR literature:
//! - Model Context Protocol (`MCP`) Open Specification (`2024-11-05` / `2025-03-26`) and
//!   JSON-RPC 2.0 Specification (`initialize`, `notifications/initialized`, `ping`, `tools/list`,
//!   `tools/call`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`).
//! - Bray, T. (RFC 8259, Dec 2017) — JSON Data Interchange Format; Fielding, R. et al.
//!   (RFC 9110, Jun 2022) — HTTP Semantics (`Authorization`, `Host`, and `Origin` validation).
//! - Boutell, T. et al. (RFC 2083, Mar 1997) — PNG Specification v1.0; Deutsch, P. & Gailly, J.-L.
//!   (RFC 1950 & RFC 1951, May 1996) — ZLIB stored blocks & `Adler-32`; IEEE 802.3 `CRC-32`;
//!   Josefsson, S. (RFC 4648, Oct 2006) — Base64 encoding.
//! - Shen, Y., Vernon, R., Baker, D. & Bax, A. (*Proc. Natl. Acad. Sci. U.S.A.* 2008, 105,
//!   4685–4690); Shen, Y. & Bax, A. (*J. Biomol. NMR* 2013, 56, 227–241); Berjanskii, M. V. &
//!   Wishart, D. S. (*J. Am. Chem. Soc.* 2005, 127, 14970–14971) — `HomologFirewall` 3/9-mer
//!   chemical-shift torsion prediction.
//! - Guo, C. et al. (*ICML* 2017, 70, 1321–1330) & Chow, C. K. (*IEEE Trans. Inf. Theory* 1970,
//!   16, 41–46) — `DatasetQcReport` calibration and selective abstention.
//! - Kay, L. E., Torchia, D. A. & Bax, A. (*Biochemistry* 1989, 28, 8972–8979); Vallurupalli, P.,
//!   Hansen, D. F. & Kay, L. E. (*Proc. Natl. Acad. Sci. U.S.A.* 2012, 109, 11177–11182); Baldwin,
//!   A. J. (*J. Magn. Reson.* 2014, 244, 114–124); Williamson, M. P. (*Prog. Nucl. Magn. Reson.
//!   Spectrosc.* 2013, 73, 1–16) — Phase 13 relaxation, `CEST`/`CPMG` exchange, and `CSP` tracking.
//! - Fulmer, G. R. et al. (*Organometallics* 2010, 29, 2176–2179); Hoye, T. R., Hanson, P. R. &
//!   Vyvyan, J. R. (*J. Org. Chem.* 1994, 59, 4096–4103); Stejskal, E. O. & Tanner, J. E. (*J.
//!   Chem. Phys.* 1965, 42, 288–292); Wu, D. H., Chen, A. D. & Johnson, C. S. Jr. (*J. Magn.
//!   Reson. A* 1995, 115, 260–264) — Phase 14 1D deconvolution, multiplet trees, and `DOSY`.
//! - De Meyer, T. et al. (*Anal. Chem.* 2008, 80, 3783–3790); Dieterle, F. et al. (*Anal. Chem.*
//!   2006, 78, 4281–4290); Trygg, J. & Wold, S. (*J. Chemom.* 2002, 16, 119–128); Westerhuis,
//!   J. A. et al. (*Metabolomics* 2008, 4, 81–89); Cloarec, O. et al. (*Anal. Chem.* 2005, 77,
//!   1282–1289) — Phase 14 `AI-Binning`, `PQN`, `PCA`, `OPLS-DA`, and `STOCSY` chemometrics.
//! - Jumper, J. et al. (*Nature* 2021, 596, 583–589); Varadi, M. et al. (*Nucleic Acids Res.*
//!   2022, 50, D439–D444; 2024, 52, D368–D375); Fowler, N. J., Sljoka, A. & Williamson, M. P.
//!   (*Nat. Commun.* 2020, 11, 5982; *Structure* 2022, 30, 925–933); Shen, Y. & Bax, A. (*J.
//!   Biomol. NMR* 2010, 48, 13–22); Haigh, C. W. & Mallion, R. B. (*Mol. Phys.* 1972, 24,
//!   955–970); Ng, A. Y., Jordan, M. I. & Weiss, Y. (*NeurIPS* 2001, 14, 849–856); Tolman, J. R.
//!   et al. (*J. Am. Chem. Soc.* 2001, 123, 1416–1424); Abramson, J. et al. (*Nature* 2024, 630,
//!   493–500); Wohlwend, J. et al. (*bioRxiv* 2024); Shrake, A. & Rupley, J. A. (*J. Mol. Biol.*
//!   1973, 79, 351–371); Vallurupalli, P., Hansen, D. F. & Kay, L. E. (*Proc. Natl. Acad. Sci.
//!   U.S.A.* 2008, 105, 11766–11771); Skrynnikov, N. R. et al. (*J. Am. Chem. Soc.* 2002, 124,
//!   12352–12360); Kass, R. E. & Raftery, A. E. (*J. Am. Stat. Assoc.* 1995, 90, 773–795) —
//!   Phase 21 AlphaFold concordance, 3D shift prediction, co-fold pose scoring, and excited states.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::af_concordance::{
    evaluate_af_nmr_concordance, parse_af_structure_model, parse_modelfree_s2_tsv_file,
    parse_pae_json_file, AfConcordanceConfig, AfIngestOptions,
};
use crate::cest::{fit_cest_global_cpu, read_cest_profiles_tsv, CestFitConfig};
use crate::chem_analyt::conformer_gen::{
    conformer_to_sdf_block, conformer_to_xyz, generate_conformers_from_smiles, ConformerGenConfig,
    MAX_CONFORMER_GEN_COUNT,
};
use crate::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, compute_dp4_probabilities, Dp4Candidate, Dp4Config, Dp4Mode,
    DEFAULT_TEMPERATURE_K,
};
use crate::chem_analyt::elucidation::{
    run_elucidation_loop, simulate_candidate_spectra, validate_candidate_smiles,
    CandidateValidationSpec, CarbonType, ElucidationExperimentKind, ForwardSimulationConfig,
    ObservedC13Peak, ObservedCrossPeak2D, ObservedH1Peak, ObservedSpectra, ScoringConfig,
    SuggestionConfig,
};
use crate::chem_analyt::heteronuclei_nmrexp::{
    assess_hetero_calibration, assess_hetero_calibration_with_warning,
    predict_all_heteronucleus_shifts_with_mode, predict_heteronucleus_shifts_with_mode,
    resolve_hetero_solvent, HeteroNucleus, HeteroPredictorMode,
};
use crate::chem_analyt::isomer_search::{
    diagnose_elucidation_residuals, expand_and_rank_regioisomers, IsomerExpansionConfig,
};
use crate::chem_analyt::AnalytMol;
use crate::classify::classify_nmr_workspace;
use crate::cofold_bridge::{
    extract_nmr_interface_restraints, ligand_spec_from_octet_str, parse_cofold_pcs_tsv_str,
    parse_cofold_rdc_tsv_str, parse_csp_restraint_str, parse_intermolecular_noe_tsv_str,
    parse_intermolecular_pre_tsv_str, score_cofold_poses, CofoldEntitySpec, CofoldRestraintBundle,
    CofoldRestraintExtractConfig, CofoldRestraintInput, PoseScoreConfig, PoseVerdict,
    StructurePoseInput,
};
use crate::cpmg::{fit_cpmg_global_cpu, read_cpmg_series_tsv, CpmgFitConfig, CpmgModel};
use crate::csp::{
    fit_csp_global_kd, track_methyl_hmqc_trajectories, track_titration_trajectories,
    AssignedAmidePeak, CspAnalysisConfig, UnassignedHsqcPeak, UnassignedTitrationStep,
};
use crate::domain_dock::{cluster_pae_domains_for_model, PaeClusterConfig};
use crate::dosy::{
    compute_b_values_s_m2, estimate_hydrodynamics, fit_stejskal_tanner_multi, read_bruker_dosy_dir,
    read_varian_dosy_dir, solve_tikhonov_ilt, BrukerDosyOverrides, DosyFitConfig, DosyNucleus,
    DosySequenceType, DosySolvent, GradientShape, IltConfig, ModelSelectionCriterion,
    SoluteCompactnessClass, VarianDosyOverrides, ILT_ARTIFACT_CAVEAT,
};
use crate::ensemble_bme::{
    cross_validate_bme, run_bme_reweighting, select_bme_theta_lcurve, BmeConfig, BmeObservable,
    BmeObservableKind,
};
use crate::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceGraphError, EvidenceNucleus, ExperimentKind,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use crate::excited_state::{
    classify_excited_state_with_controls, parse_exchange_observations_tsv_with_meta,
    AltConformerInput, ExcitedStateConfig, MAX_ALT_STRUCTURES,
};
use crate::metabolomics::{
    compute_stocsy_at_ppm, run_metabolomics_pipeline, BiofluidMaskPreset, BucketingMethod,
    CohortSample1D, MetabolomicsPipelineConfig, NormalizationMethod, ScalingMethod,
};
use crate::multiplet::{
    analyze_multiplet_region, format_journal_nmr_report, JournalNmrReport, MultipletConfig,
    PublicationStyle, ReportNucleus, ReportedSignal, TextEncoding,
};
use crate::nef::read_nef_str;
use crate::nmr1d::{
    auto_calibrate_solvent_1d, deconvolve_spectrum_1d, estimate_noise_sigma_1d,
    load_processed_spectrum_1d, match_trace_impurities, pick_peaks_1d, DeconvolveConfig1D,
    PeakPickConfig1D,
};
use crate::nmrstar::{read_star_str_all_atoms, write_star_with_header, Reference};
use crate::peaks::{
    experiment_rules, is_backbone_experiment, read_peaks_str, write_peaks, Peak,
    ALL_EXPERIMENT_NAMES, EXPERIMENT_NAMES,
};
use crate::potenci::{predict_potenci_coil_shifts, PotenciConditions};
use crate::priors::{
    estimate_reference_offsets_detailed, sync_detailed_reference_offsets, Priors, ATOMS,
};
use crate::project::{
    builtin_starting_points, diff_projects, encode_share_fragment, inspect_project_bytes,
    load_builtin_starting_point, load_project_bytes, save_project_bytes, AssetStorage,
    FerricProject, ProjectError, ProjectKind, ProvenanceEvent, SanitizeOptions, StorageMode,
    DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, SHARE_FRAGMENT_MAX_BYTES, SHARE_FRAGMENT_WARN_BYTES,
};
use crate::pulprog::interpret_experiment_dir;
use crate::qc::{apply_dataset_qc_to_assignments, evaluate_dataset_qc};
use crate::qm_multiplet::QmFitResult;
use crate::reaction_monitor::{
    detect_reacting_mixture_drift, estimate_svd_rank, extract_roi_trajectories, fit_kinetic_model,
    ingest_stacked_csv_str, ingest_stacked_jcamp_str, normalize_and_align_series, run_mcr_als,
    select_best_kinetic_model, synthesize_five_component_reaction, DriftDetectionConfig,
    IngestConfig, IngestNormalization, KineticFitConfig, KineticModelKind, McrAlsConfig,
    ModelComparisonRow, ReactionSeries, RoiSpec, SpeciesRole, SyntheticReactionConfig,
    SyntheticReactionGroundTruth,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::reaction_monitor::{
    ingest_directory_series_bounded, DirectoryIngestErrorKind, DirectoryIngestLimits,
};
use crate::relax_fit::{decay_inputs_from_series, fit_decay_batch_cpu, ExpFitConfig};
use crate::relax_io::{parse_relax_series_nef_str, parse_relax_series_tsv_str};
use crate::solver::{assign, prepare_scoring_priors, AnnealConfig, ScoreConfig};
use crate::spinsystems::Tolerances;
use crate::starting_point_planner::{build_starting_point_plan, PlannerInput, PlannerLabeling};
use crate::struct_shifts::{
    predict_structure_shifts_with_firewall, StructShiftConfig, StructureModel,
};
use crate::torsion_db::{
    sha256_hex, HomologFirewall, HomologFirewallQuery, TorsionPredictionClass,
    DEFAULT_FIREWALL_MAX_SEQ_IDENTITY,
};

/// Required JSON-RPC protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Default negotiated Model Context Protocol revision.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Supported MCP protocol revisions accepted during `initialize` negotiation.
pub const SUPPORTED_MCP_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

/// Maximum single JSON-RPC frame size (`16 MiB`) accepted over `stdio` or HTTP.
pub const MAX_MCP_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Maximum resource file size (`8 MiB`) returned by `resources/read`.
pub const MAX_RESOURCE_READ_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum text/TSV/JSON/restraint file size (`16 MiB`) read by Phase 21 MCP tools.
pub const MAX_MCP_PHASE21_TEXT_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum 3D structure file size (`64 MiB`, `.cif`/`.pdb`) read by Phase 21 MCP tools.
pub const MAX_MCP_STRUCTURE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum `.ferric` / `.ferric-template` archive file size (`64 MiB`) read by Phase 31 MCP tools.
pub const MAX_MCP_PROJECT_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum number of candidate co-fold complex poses evaluated in one `score_cofold_poses` call (`32`).
pub const MAX_MCP_COFOLD_POSES: usize = 32;

/// Maximum cumulative byte size across all candidate poses in one `score_cofold_poses` call (`128 MiB`).
pub const MAX_MCP_COFOLD_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum directory recursion depth (`4`) permitted when validating MCP reaction directories.
pub const MAX_MCP_REACTION_DEPTH: usize = 4;

/// Maximum total regular file count (`512`) permitted inside a sandboxed MCP reaction directory.
pub const MAX_MCP_REACTION_FILES: usize = 512;

/// Maximum cumulative byte size (`64 MiB`) permitted across all files in an MCP reaction directory.
pub const MAX_MCP_REACTION_TOTAL_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum length in ASCII characters for sanitized MCP parse/domain error messages (`160`).
pub const MAX_MCP_ERROR_MESSAGE_CHARS: usize = 160;

/// Maximum inline amino-acid sequence length accepted by Phase 34 MCP tools.
const MAX_MCP_SEQ_CHARS: usize = 16_384;

/// Maximum inline observable count accepted by `ensemble_bme_reweight`.
const MAX_MCP_BME_OBSERVABLES: usize = 4_096;

/// Maximum conformer count accepted by `ensemble_bme_reweight`.
const MAX_MCP_BME_CONFORMERS: usize = 4_096;

/// Maximum `theta_grid` length accepted by `ensemble_bme_reweight`.
const MAX_MCP_BME_THETA_GRID: usize = 64;

/// Maximum inline candidate count accepted by `elucidate_structure_loop` and `conformer_dp4_score`.
const MAX_MCP_P35_CANDIDATES: usize = 64;

/// Maximum inline SMILES string length accepted by Phase 35 MCP tools.
const MAX_MCP_P35_SMILES_CHARS: usize = 4_096;

/// Maximum inline peak count per experiment accepted by `elucidate_structure_loop`.
const MAX_MCP_P35_PEAKS: usize = 1_024;

/// Maximum conformers per candidate accepted by `conformer_dp4_score`.
const MAX_MCP_P35_CONFORMERS: usize = 256;

/// Maximum shift array length per nucleus accepted by `conformer_dp4_score`.
const MAX_MCP_P35_SHIFTS: usize = 512;

/// JSON-RPC 2.0 standard parse error (`Invalid JSON was received by the server`).
pub const ERR_PARSE_ERROR: i32 = -32700;
/// JSON-RPC 2.0 standard invalid request (`The JSON sent is not a valid Request object`).
pub const ERR_INVALID_REQUEST: i32 = -32600;
/// JSON-RPC 2.0 standard method not found (`The method does not exist / is not available`).
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
/// JSON-RPC 2.0 standard invalid method parameter(s).
pub const ERR_INVALID_PARAMS: i32 = -32602;
/// JSON-RPC 2.0 standard internal error.
pub const ERR_INTERNAL_ERROR: i32 = -32603;

/// MCP server-defined error code for path sandboxing or credential-guard violations.
pub const ERR_SECURITY_VIOLATION: i32 = -32001;
/// MCP server-defined error code when a mutating action is blocked in `ReadOnly` mode.
pub const ERR_READ_ONLY_DENIED: i32 = -32002;
/// MCP server-defined error code when a requested `nmr://` resource URI does not exist.
pub const ERR_RESOURCE_NOT_FOUND: i32 = -32003;

const FORBIDDEN_CREDENTIAL_NAMES: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".kube",
    ".docker",
    ".git-credentials",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
];

// ============================================================================
// Pure-Rust RFC 4648 Base64 & RFC 2083 RGBA PNG Helpers
// ============================================================================

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode arbitrary bytes as standard padded RFC 4648 Base64.
pub fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(BASE64_ALPHABET[((triple >> 18) & 0x3F) as usize] as char);
        out.push(BASE64_ALPHABET[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64_ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64_ALPHABET[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Decode standard RFC 4648 Base64 (ignoring ASCII whitespace) into raw bytes.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let filtered: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    if !filtered.len().is_multiple_of(4) {
        return Err("invalid Base64 length (must be a multiple of 4)".to_string());
    }
    let decode_sextet = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid Base64 byte 0x{b:02x}")),
        }
    };

    let mut out = Vec::with_capacity((filtered.len() / 4) * 3);
    for (ci, chunk) in filtered.chunks_exact(4).enumerate() {
        let is_last = ci + 1 == filtered.len() / 4;
        let pad = if chunk[3] == b'=' {
            if chunk[2] == b'=' {
                2
            } else {
                1
            }
        } else {
            0
        };
        if pad > 0 && !is_last {
            return Err("unexpected Base64 '=' padding outside final quantum".to_string());
        }
        if chunk[2] == b'=' && chunk[3] != b'=' {
            return Err("invalid Base64 '=X' padding".to_string());
        }

        let s0 = decode_sextet(chunk[0])? as u32;
        let s1 = decode_sextet(chunk[1])? as u32;
        let s2 = if pad >= 2 {
            0
        } else {
            decode_sextet(chunk[2])? as u32
        };
        let s3 = if pad >= 1 {
            0
        } else {
            decode_sextet(chunk[3])? as u32
        };
        let triple = (s0 << 18) | (s1 << 12) | (s2 << 6) | s3;
        out.push(((triple >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if pad < 1 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in chunk_type.iter().chain(data.iter()) {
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

fn adler32_checksum(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

fn append_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

/// Encode an 8-bit RGBA framebuffer (`width * height * 4` bytes) as a valid RFC 2083 PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PNG width and height must both be >= 1".to_string());
    }
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| "PNG row byte length overflow".to_string())?;
    let expected_len = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG buffer byte length overflow".to_string())?;
    if rgba.len() != expected_len {
        return Err(format!(
            "RGBA buffer length mismatch: got {} bytes, expected {} ({width}x{height}x4)",
            rgba.len(),
            expected_len
        ));
    }

    let raw_scanline_len = (row_bytes + 1)
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG scanline length overflow".to_string())?;
    let mut raw_scanlines = Vec::with_capacity(raw_scanline_len);
    for row in rgba.chunks_exact(row_bytes) {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        raw_scanlines.extend_from_slice(row);
    }

    // RFC 1950 ZLIB stream wrapping uncompressed stored DEFLATE blocks (max 65,535 bytes each)
    let mut zlib =
        Vec::with_capacity(raw_scanlines.len() + (raw_scanlines.len() / 65535 + 1) * 5 + 6);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF = deflate 32K window, FLG = no dict, check bits valid
    let chunks: Vec<&[u8]> = raw_scanlines.chunks(65_535).collect();
    for (idx, block) in chunks.iter().enumerate() {
        let is_final = idx + 1 == chunks.len();
        zlib.push(u8::from(is_final)); // BFINAL | BTYPE=00 (stored)
        let len16 = block.len() as u16;
        let nlen16 = !len16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&nlen16.to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32_checksum(&raw_scanlines).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8 bits per channel
    ihdr[9] = 6; // Color type 6 = RGBA
    ihdr[10] = 0; // Compression = deflate
    ihdr[11] = 0; // Filter = adaptive
    ihdr[12] = 0; // Interlace = none
    append_png_chunk(&mut png, b"IHDR", &ihdr);
    append_png_chunk(&mut png, b"IDAT", &zlib);
    append_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

// ============================================================================
// Security Policy, Access Modes & Canonicalized Path Sandbox (`T15.1` & `T15.3`)
// ============================================================================

/// Capability tier governing whether MCP tools may mutate files inside `allowed_roots`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum McpAccessMode {
    /// Default-safe read-only inspection, QC triage, and torsion prediction mode.
    #[default]
    ReadOnly,
    /// Explicit opt-in read-write mode enabling curated peak TSV and NMR-STAR shift exports
    /// strictly inside canonicalized `allowed_roots`.
    ReadWrite,
}

impl McpAccessMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::ReadWrite => "read-write",
        }
    }

    pub fn cli_flag(self) -> &'static str {
        match self {
            Self::ReadOnly => "--read-only",
            Self::ReadWrite => "--read-write",
        }
    }
}

impl fmt::Display for McpAccessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Classification of security or sandbox rejections produced by [`McpSecurityPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpSecurityErrorKind {
    NoAllowedRoots,
    NullByteOrInvalidPath,
    ParentTraversal,
    CredentialPathBlocked,
    SymlinkEscape,
    OutsideAllowedRoots,
    ReadOnlyModeDenied,
    PathNotFound,
    IoError,
}

impl McpSecurityErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoAllowedRoots => "no_allowed_roots",
            Self::NullByteOrInvalidPath => "null_byte_or_invalid_path",
            Self::ParentTraversal => "parent_traversal",
            Self::CredentialPathBlocked => "credential_path_blocked",
            Self::SymlinkEscape => "symlink_escape",
            Self::OutsideAllowedRoots => "outside_allowed_roots",
            Self::ReadOnlyModeDenied => "read_only_mode_denied",
            Self::PathNotFound => "path_not_found",
            Self::IoError => "io_error",
        }
    }

    pub fn rpc_code(self) -> i32 {
        match self {
            Self::ReadOnlyModeDenied => ERR_READ_ONLY_DENIED,
            Self::PathNotFound => ERR_RESOURCE_NOT_FOUND,
            Self::NoAllowedRoots
            | Self::NullByteOrInvalidPath
            | Self::ParentTraversal
            | Self::CredentialPathBlocked
            | Self::SymlinkEscape
            | Self::OutsideAllowedRoots => ERR_SECURITY_VIOLATION,
            Self::IoError => ERR_INTERNAL_ERROR,
        }
    }
}

/// Structured security/sandbox error convertible into both JSON-RPC errors and MCP tool blocks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpSecurityError {
    pub kind: McpSecurityErrorKind,
    pub message: String,
}

impl McpSecurityError {
    pub fn new(kind: McpSecurityErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn to_json_rpc_error(&self) -> JsonRpcError {
        JsonRpcError {
            code: self.kind.rpc_code(),
            message: self.message.clone(),
            data: Some(json!({
                "errorKind": self.kind.as_str(),
            })),
        }
    }

    pub fn to_tool_error_result(&self) -> McpCallToolResult {
        let code = self.kind.rpc_code();
        let kind = self.kind.as_str();
        McpCallToolResult {
            content: vec![McpContentBlock::text(format!(
                "[MCP security/{kind} ({code})]: {}",
                self.message
            ))],
            is_error: Some(true),
            structured_content: Some(json!({
                "error": {
                    "code": code,
                    "kind": kind,
                    "message": self.message,
                }
            })),
        }
    }
}

impl fmt::Display for McpSecurityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.message)
    }
}

/// Workspace sandbox and read/write permission policy enforced across all MCP tools and resources.
#[derive(Clone, Debug)]
pub struct McpSecurityPolicy {
    allowed_roots: Vec<PathBuf>,
    access_mode: McpAccessMode,
    hide_write_tools_in_read_only: bool,
}

impl Default for McpSecurityPolicy {
    fn default() -> Self {
        Self::empty_read_only()
    }
}

impl McpSecurityPolicy {
    /// Construct an empty `ReadOnly` policy with zero filesystem roots (blocks all file access).
    pub fn empty_read_only() -> Self {
        Self {
            allowed_roots: Vec::new(),
            access_mode: McpAccessMode::ReadOnly,
            hide_write_tools_in_read_only: false,
        }
    }

    /// Construct an in-memory access policy with zero filesystem roots for `access_mode`
    /// (`wasm32`-compatible).
    pub fn for_access_mode(access_mode: McpAccessMode) -> Self {
        Self {
            allowed_roots: Vec::new(),
            access_mode,
            hide_write_tools_in_read_only: false,
        }
    }

    /// Construct a policy canonicalizing every root directory in `allowed_roots`.
    pub fn new<I, P>(allowed_roots: I, access_mode: McpAccessMode) -> Result<Self, McpSecurityError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut canonical_roots = Vec::new();
        for root_ref in allowed_roots {
            let root = root_ref.as_ref();
            let canon = fs::canonicalize(root).map_err(|e| {
                McpSecurityError::new(
                    McpSecurityErrorKind::IoError,
                    format!("failed to canonicalize allowed workspace root: {e}"),
                )
            })?;
            if !canon.is_dir() {
                return Err(McpSecurityError::new(
                    McpSecurityErrorKind::NullByteOrInvalidPath,
                    "allowed workspace root must be an existing directory",
                ));
            }
            if !canonical_roots.contains(&canon) {
                canonical_roots.push(canon);
            }
        }
        Ok(Self {
            allowed_roots: canonical_roots,
            access_mode,
            hide_write_tools_in_read_only: false,
        })
    }

    /// Convenience constructor for the default `ReadOnly` sandbox over `allowed_roots`.
    pub fn read_only<I, P>(allowed_roots: I) -> Result<Self, McpSecurityError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::new(allowed_roots, McpAccessMode::ReadOnly)
    }

    /// Convenience constructor for `ReadWrite` sandbox mode over `allowed_roots`.
    pub fn read_write<I, P>(allowed_roots: I) -> Result<Self, McpSecurityError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::new(allowed_roots, McpAccessMode::ReadWrite)
    }

    /// Configure whether `tools/list` omits mutating tools altogether when `ReadOnly` is active.
    pub fn with_hide_write_tools_in_read_only(mut self, hide: bool) -> Self {
        self.hide_write_tools_in_read_only = hide;
        self
    }

    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    pub fn access_mode(&self) -> McpAccessMode {
        self.access_mode
    }

    pub fn set_access_mode(&mut self, access_mode: McpAccessMode) {
        self.access_mode = access_mode;
    }

    pub fn hide_write_tools_in_read_only(&self) -> bool {
        self.hide_write_tools_in_read_only
    }

    /// Verify that `McpAccessMode::ReadWrite` is active before executing a mutating tool.
    pub fn require_write_access(&self, tool_name: &str) -> Result<(), McpSecurityError> {
        if self.access_mode != McpAccessMode::ReadWrite {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::ReadOnlyModeDenied,
                format!(
                    "mutating tool '{tool_name}' is blocked because MCP server is in ReadOnly mode"
                ),
            ));
        }
        Ok(())
    }

    /// Resolve and validate an existing path inside `allowed_roots`, rejecting null bytes, `..`
    /// traversal, hidden credential paths, and symlinks resolving outside `allowed_roots`.
    pub fn resolve_sandboxed_path(&self, raw_path: &str) -> Result<PathBuf, McpSecurityError> {
        self.resolve_internal(raw_path, false)
    }

    /// Resolve and validate an output write path (which may or may not exist yet) inside
    /// `allowed_roots`, enforcing `ReadWrite` mode, symlink containment, and credential guards.
    pub fn resolve_sandboxed_write_path(
        &self,
        raw_path: &str,
        tool_name: &str,
    ) -> Result<PathBuf, McpSecurityError> {
        self.require_write_access(tool_name)?;
        self.resolve_internal(raw_path, true)
    }

    /// Format a resolved sandboxed path as a clean workspace-relative string without host prefixes.
    pub fn relativize_display_path(&self, resolved: &Path) -> String {
        for (idx, root) in self.allowed_roots.iter().enumerate() {
            if let Ok(rel) = resolved.strip_prefix(root) {
                let raw_rel = path_to_forward_slashes(rel);
                let rel_str = if raw_rel.is_empty() {
                    raw_rel
                } else {
                    sanitize_untrusted_path_label(&raw_rel)
                };
                let label = if rel_str.is_empty() { "." } else { &rel_str };
                return if self.allowed_roots.len() == 1 {
                    label.to_string()
                } else {
                    format!("root[{idx}]/{label}")
                };
            }
        }
        resolved
            .file_name()
            .and_then(|n| n.to_str())
            .map(sanitize_untrusted_path_label)
            .unwrap_or_else(|| ".".to_string())
    }

    fn resolve_internal(
        &self,
        raw_path: &str,
        allow_create_leaf: bool,
    ) -> Result<PathBuf, McpSecurityError> {
        if raw_path.contains('\0') {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::NullByteOrInvalidPath,
                "path contains a forbidden null byte",
            ));
        }
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::NullByteOrInvalidPath,
                "path must not be empty",
            ));
        }
        if has_forbidden_uri_scheme_str(trimmed) {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::NullByteOrInvalidPath,
                "URI schemes are forbidden in sandboxed MCP file paths",
            ));
        }
        if self.allowed_roots.is_empty() {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::NoAllowedRoots,
                "no allowed workspace roots are configured on this MCP server",
            ));
        }

        let input_path = Path::new(trimmed);
        validate_lexical_components(input_path)?;

        let candidate_paths: Vec<PathBuf> = if input_path.is_absolute() {
            vec![input_path.to_path_buf()]
        } else {
            self.allowed_roots
                .iter()
                .map(|r| r.join(input_path))
                .collect()
        };

        let mut saw_symlink = false;
        let mut saw_outside_root = false;
        let mut first_credential_err: Option<McpSecurityError> = None;

        for cand in &candidate_paths {
            if path_chain_contains_symlink(&self.allowed_roots, cand) {
                saw_symlink = true;
            }

            if let Ok(canon) = fs::canonicalize(cand) {
                if let Some(matched_root) = self
                    .allowed_roots
                    .iter()
                    .find(|root| canon.starts_with(root.as_path()))
                {
                    if let Ok(rel) = canon.strip_prefix(matched_root) {
                        if let Err(cred_err) = validate_relative_credential_components(rel) {
                            first_credential_err = Some(cred_err);
                            continue;
                        }
                    }
                    return Ok(canon);
                }
                saw_outside_root = true;
            } else if allow_create_leaf {
                // Reject dangling symlinks at or above the target path immediately.
                if fs::symlink_metadata(cand)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false)
                {
                    return Err(McpSecurityError::new(
                        McpSecurityErrorKind::SymlinkEscape,
                        "refusing to write through a dangling symlink",
                    ));
                }

                // Walk upward to the deepest existing ancestor, canonicalize it, and verify containment.
                let mut cur: Option<&Path> = cand.parent();
                let mut tail_segments: Vec<String> = Vec::new();
                if let Some(leaf) = cand.file_name().and_then(|s| s.to_str()) {
                    tail_segments.push(leaf.to_string());
                } else {
                    continue;
                }

                while let Some(anc) = cur {
                    if let Ok(meta) = fs::symlink_metadata(anc) {
                        if meta.file_type().is_symlink() {
                            saw_symlink = true;
                        }
                        if let Ok(canon_anc) = fs::canonicalize(anc) {
                            if let Some(matched_root) = self
                                .allowed_roots
                                .iter()
                                .find(|root| canon_anc.starts_with(root.as_path()))
                            {
                                let mut full = canon_anc;
                                for seg in tail_segments.iter().rev() {
                                    full.push(seg);
                                }
                                if let Ok(rel) = full.strip_prefix(matched_root) {
                                    if let Err(cred_err) =
                                        validate_relative_credential_components(rel)
                                    {
                                        first_credential_err = Some(cred_err);
                                        break;
                                    }
                                }
                                return Ok(full);
                            }
                            saw_outside_root = true;
                        }
                        break;
                    }
                    if let Some(seg) = anc.file_name().and_then(|s| s.to_str()) {
                        tail_segments.push(seg.to_string());
                        cur = anc.parent();
                    } else {
                        break;
                    }
                }
            }
        }

        if let Some(cred_err) = first_credential_err {
            return Err(cred_err);
        }
        if saw_symlink && saw_outside_root {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::SymlinkEscape,
                "symlink target resolves outside allowed workspace roots",
            ));
        }
        if saw_symlink {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::SymlinkEscape,
                "symlink target is dangling or resolves outside allowed workspace roots",
            ));
        }
        if saw_outside_root || input_path.is_absolute() {
            return Err(McpSecurityError::new(
                McpSecurityErrorKind::OutsideAllowedRoots,
                "requested path resolves outside allowed workspace roots",
            ));
        }
        Err(McpSecurityError::new(
            McpSecurityErrorKind::PathNotFound,
            "requested workspace path does not exist",
        ))
    }
}

fn is_forbidden_credential_segment(seg: &str) -> bool {
    let lower = seg.to_ascii_lowercase();
    FORBIDDEN_CREDENTIAL_NAMES.contains(&lower.as_str()) || lower.starts_with(".env.")
}

fn validate_lexical_components(path: &Path) -> Result<(), McpSecurityError> {
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                return Err(McpSecurityError::new(
                    McpSecurityErrorKind::ParentTraversal,
                    "relative parent traversal ('..') is forbidden in MCP paths",
                ));
            }
            Component::Normal(os) => {
                let s = os.to_str().ok_or_else(|| {
                    McpSecurityError::new(
                        McpSecurityErrorKind::NullByteOrInvalidPath,
                        "non-UTF-8 path segment is forbidden",
                    )
                })?;
                if is_forbidden_credential_segment(s) {
                    return Err(McpSecurityError::new(
                        McpSecurityErrorKind::CredentialPathBlocked,
                        format!("access to sensitive credential path segment '{s}' is forbidden"),
                    ));
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    Ok(())
}

fn validate_relative_credential_components(rel: &Path) -> Result<(), McpSecurityError> {
    for comp in rel.components() {
        if let Component::Normal(os) = comp {
            if let Some(s) = os.to_str() {
                if is_forbidden_credential_segment(s) {
                    return Err(McpSecurityError::new(
                        McpSecurityErrorKind::CredentialPathBlocked,
                        format!(
                            "resolved path enters forbidden credential file or directory '{s}'"
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn path_chain_contains_symlink(roots: &[PathBuf], candidate: &Path) -> bool {
    let mut cur = PathBuf::new();
    let mut inside_root = false;
    for comp in candidate.components() {
        cur.push(comp.as_os_str());
        if inside_root {
            if fs::symlink_metadata(&cur)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                return true;
            }
        } else if roots.iter().any(|r| r == &cur)
            || fs::canonicalize(&cur)
                .ok()
                .is_some_and(|canon| roots.iter().any(|r| r == &canon))
        {
            inside_root = true;
        }
    }
    false
}

fn path_to_forward_slashes(path: &Path) -> String {
    let mut parts = Vec::new();
    for c in path.components() {
        if let Component::Normal(s) = c {
            if let Some(txt) = s.to_str() {
                parts.push(txt);
            }
        }
    }
    parts.join("/")
}

/// Detect ANY URI scheme (`http://`, `https://`, `file://`, `ftp://`, `s3://`, `data:`,
/// `javascript:`, `blob:`, `mailto:`, `ssh:`, etc.) while leaving single-letter Windows drive
/// prefixes (`C:\...`) to the lexical path sandbox guard.
fn has_forbidden_uri_scheme_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.contains("://") {
        return true;
    }
    if let Some((scheme, _rest)) = trimmed.split_once(':') {
        if (2..=24).contains(&scheme.len()) {
            let bytes = scheme.as_bytes();
            let valid_scheme = bytes[0].is_ascii_alphabetic()
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
            if valid_scheme {
                return true;
            }
        }
    }
    false
}

/// Collapse non-printable/non-ASCII bytes to ASCII spaces and cap length to `<= max_chars` (`160`).
fn truncate_printable_ascii(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_chars + 16));
    let mut prev_space = false;
    for b in raw.bytes() {
        let ch = if (0x20..=0x7E).contains(&b) {
            b as char
        } else {
            ' '
        };
        if ch == ' ' {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
            }
            prev_space = true;
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.len() <= max_chars {
        trimmed.to_string()
    } else if max_chars > 3 {
        format!("{}...", &trimmed[..max_chars - 3])
    } else {
        trimmed[..max_chars].to_string()
    }
}

/// Static placeholder substituted for any untrusted (file-, directory- or header-derived) string
/// that fails the MCP output allowlist, so attacker-controlled content never reaches LLM context.
pub const MCP_NON_CONFORMING_PLACEHOLDER: &str = "<non-conforming>";

/// Maximum length of an untrusted identifier (pulse program, residue/atom/chain label, sample id)
/// that may be echoed verbatim in MCP tool output (`64`).
pub const MAX_MCP_UNTRUSTED_LABEL_CHARS: usize = 64;

/// Maximum length of one untrusted path component (file or directory name) echoed in MCP output.
pub const MAX_MCP_UNTRUSTED_PATH_COMPONENT_CHARS: usize = 64;

/// Allowlist check for an untrusted identifier: `^[A-Za-z0-9_.+*-]{1,64}$` (`*` admits IUPAC
/// pseudo-atoms such as `HD1*`). No whitespace, quotes, brackets, control or non-ASCII characters.
pub fn is_conforming_untrusted_label(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= MAX_MCP_UNTRUSTED_LABEL_CHARS
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'*' | b'-'))
}

/// Return `raw` (trimmed) when it passes [`is_conforming_untrusted_label`], else
/// [`MCP_NON_CONFORMING_PLACEHOLDER`].
pub fn sanitize_untrusted_label(raw: &str) -> String {
    let t = raw.trim();
    if is_conforming_untrusted_label(t) {
        t.to_string()
    } else {
        MCP_NON_CONFORMING_PLACEHOLDER.to_string()
    }
}

/// Allowlist-validate a Bruker / Varian pulse program name: one pair of enclosing Bruker `<...>`
/// brackets is stripped, then the name must match `^[A-Za-z0-9_.+-]{1,64}$`; otherwise
/// [`MCP_NON_CONFORMING_PLACEHOLDER`] is returned.
pub fn sanitize_untrusted_pulse_program_name(raw: &str) -> String {
    let t = raw.trim();
    let inner = t
        .strip_prefix('<')
        .and_then(|x| x.strip_suffix('>'))
        .unwrap_or(t)
        .trim();
    let ok = !inner.is_empty()
        && inner.len() <= MAX_MCP_UNTRUSTED_LABEL_CHARS
        && inner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'));
    if ok {
        inner.to_string()
    } else {
        MCP_NON_CONFORMING_PLACEHOLDER.to_string()
    }
}

fn is_conforming_path_component(comp: &str) -> bool {
    !comp.is_empty()
        && comp.len() <= MAX_MCP_UNTRUSTED_PATH_COMPONENT_CHARS
        && comp
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
}

/// Sanitize a `/`-separated workspace-relative display path: every component must match
/// `^[A-Za-z0-9_.+-]{1,64}$`, otherwise that component is replaced by
/// [`MCP_NON_CONFORMING_PLACEHOLDER`] (file and directory names are attacker-controllable).
pub fn sanitize_untrusted_path_label(raw: &str) -> String {
    if raw.is_empty() {
        return MCP_NON_CONFORMING_PLACEHOLDER.to_string();
    }
    raw.split('/')
        .map(|comp| {
            if is_conforming_path_component(comp) {
                comp
            } else {
                MCP_NON_CONFORMING_PLACEHOLDER
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Characters that are never echoed in MCP tool output: C0/C1 controls other than `\n` / `\t`,
/// Unicode bidirectional overrides/isolates, zero-width and other format (`Cf`) characters, and
/// line/paragraph separators.
fn is_forbidden_output_char(ch: char) -> bool {
    (ch.is_control() && ch != '\n' && ch != '\t')
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{206F}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

/// Per-`tools/call` registry of untrusted strings parsed from workspace files (residue / atom /
/// chain labels, sample ids, pulse program names, file names, header fields) that FAIL the
/// identifier allowlist. Every registered value is scrubbed from the success-path output before
/// it is returned, including occurrences embedded inside server-generated prose (warnings,
/// reasons, reports).
#[derive(Clone, Debug, Default)]
struct UntrustedTaintSet {
    values: BTreeSet<String>,
}

/// Object keys in parsed-input structs that hold server/parser-generated prose (never harvested
/// as taint; their embedded untrusted substrings are scrubbed via the other harvested fields).
const TAINT_HARVEST_SKIP_KEYS: &[&str] = &[
    "diagnostics",
    "warnings",
    "processing_warnings",
    "notes",
    "caveat",
    "coord_text",
    "message",
    "summary",
    "missing_input_hints",
];

impl UntrustedTaintSet {
    fn add(&mut self, raw: &str) {
        let t = raw.trim();
        if !t.is_empty() && !is_conforming_untrusted_label(t) {
            self.values.insert(t.to_string());
            if t.len() != raw.len() {
                self.values.insert(raw.to_string());
            }
        }
    }

    fn add_path_components(&mut self, raw: &str) {
        for comp in raw.split(['/', '\\']) {
            if !comp.is_empty() && !is_conforming_path_component(comp) {
                self.values.insert(comp.to_string());
                self.add(comp);
            }
        }
    }

    fn harvest_value(&mut self, v: &Value) {
        match v {
            Value::String(s) => self.add(s),
            Value::Array(a) => a.iter().for_each(|x| self.harvest_value(x)),
            Value::Object(m) => {
                for (k, x) in m {
                    self.add(k);
                    if !TAINT_HARVEST_SKIP_KEYS.contains(&k.as_str()) {
                        self.harvest_value(x);
                    }
                }
            }
            _ => {}
        }
    }

    fn scrub_string(&self, s: &str) -> String {
        if s.chars().any(is_forbidden_output_char) {
            return MCP_NON_CONFORMING_PLACEHOLDER.to_string();
        }
        // Any string passing the identifier allowlist cannot contain a non-conforming taint
        // (taints fail the allowlist through a disallowed character or by exceeding 64 chars).
        if is_conforming_untrusted_label(s) || self.values.is_empty() {
            return s.to_string();
        }
        if self.values.contains(s) || self.values.contains(s.trim()) {
            return MCP_NON_CONFORMING_PLACEHOLDER.to_string();
        }
        let mut out = s.to_string();
        // Longest taints first so overlapping prefixes are removed in full.
        let mut ordered: Vec<&String> = self
            .values
            .iter()
            .filter(|t| t.chars().count() >= 3)
            .collect();
        ordered.sort_by_key(|t| std::cmp::Reverse(t.len()));
        for t in ordered {
            if out.contains(t.as_str()) {
                out = out.replace(t.as_str(), MCP_NON_CONFORMING_PLACEHOLDER);
            }
        }
        out
    }

    fn scrub_value(&self, v: &mut Value) {
        match v {
            Value::String(s) => {
                let cleaned = self.scrub_string(s);
                if cleaned != *s {
                    *s = cleaned;
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| self.scrub_value(x)),
            Value::Object(m) => {
                let old = std::mem::take(m);
                for (k, mut x) in old {
                    self.scrub_value(&mut x);
                    let mut nk = self.scrub_string(&k);
                    if nk != k {
                        let base = nk.clone();
                        let mut n = 2usize;
                        while m.contains_key(&nk) {
                            nk = format!("{base}#{n}");
                            n += 1;
                        }
                    }
                    m.insert(nk, x);
                }
            }
            _ => {}
        }
    }
}

/// Scrub a successful `tools/call` result: remove every registered untrusted string and every
/// forbidden control/bidi/format character from `structuredContent`, then re-render the JSON text
/// content block from the scrubbed payload so both views stay consistent.
fn scrub_untrusted_tool_output(result: &mut McpCallToolResult, taint: &UntrustedTaintSet) {
    let Some(sc) = result.structured_content.as_mut() else {
        return;
    };
    let original_pretty = serde_json::to_string_pretty(sc).ok();
    taint.scrub_value(sc);
    let new_pretty = serde_json::to_string_pretty(sc).ok();
    for block in &mut result.content {
        if let McpContentBlock::Text { text } = block {
            if original_pretty.as_deref() == Some(text.as_str()) {
                if let Some(ref np) = new_pretty {
                    *text = np.clone();
                }
            } else {
                *text = taint.scrub_string(text);
            }
        }
    }
}

/// Sanitize any general MCP domain error message to printable ASCII `<= 160` characters.
pub fn sanitize_mcp_error_message(raw: &str) -> String {
    truncate_printable_ascii(raw, MAX_MCP_ERROR_MESSAGE_CHARS)
}

/// Closed, static error category enum for structured MCP parse and domain errors.
/// Guarantees ZERO untrusted file/argument substrings are ever echoed into LLM context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StructuredErrorCategory {
    EmptyInput,
    MissingHeaderOrColumns,
    InvalidNumericValue,
    InvalidSignOrMode,
    InvalidAtomOrResidue,
    DuplicateEntry,
    MissingRequiredField,
    InsufficientData,
    ProvenanceOrPlddt,
    IoFailure,
    FitOrSolverFailure,
    InvalidFormat,
}

impl StructuredErrorCategory {
    const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyInput => "empty_input",
            Self::MissingHeaderOrColumns => "missing_header_or_columns",
            Self::InvalidNumericValue => "invalid_numeric_value",
            Self::InvalidSignOrMode => "invalid_sign_or_mode",
            Self::InvalidAtomOrResidue => "invalid_atom_or_residue",
            Self::DuplicateEntry => "duplicate_entry",
            Self::MissingRequiredField => "missing_required_field",
            Self::InsufficientData => "insufficient_data",
            Self::ProvenanceOrPlddt => "provenance_or_plddt",
            Self::IoFailure => "io_failure",
            Self::FitOrSolverFailure => "fit_or_solver_failure",
            Self::InvalidFormat => "invalid_format",
        }
    }
}

/// Extract a purely numeric positive index following any of `prefixes` (case-insensitive) in `raw`.
/// Never returns any non-digit substring from `raw`.
fn extract_numeric_location(raw_lower: &str, prefixes: &[&str]) -> Option<usize> {
    let bytes = raw_lower.as_bytes();
    for prefix in prefixes {
        let mut search_from = 0usize;
        while let Some(rel) = raw_lower[search_from..].find(prefix) {
            let start = search_from + rel + prefix.len();
            // Ensure prefix starts at a word boundary (or start of string)
            let boundary_ok =
                search_from + rel == 0 || !bytes[search_from + rel - 1].is_ascii_alphanumeric();
            if boundary_ok {
                let mut i = start;
                while i < bytes.len() && matches!(bytes[i], b' ' | b':' | b'=' | b'#') {
                    i += 1;
                }
                let digit_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i > digit_start {
                    if let Ok(n) = raw_lower[digit_start..i].parse::<usize>() {
                        if n > 0 {
                            return Some(n);
                        }
                    }
                }
            }
            search_from = start.min(raw_lower.len());
        }
    }
    None
}

/// Classify a parser or domain error into a closed static [`StructuredErrorCategory`].
fn classify_structured_error_category(raw_lower: &str) -> StructuredErrorCategory {
    if raw_lower.contains("duplicate") || raw_lower.contains("near-duplicate") {
        StructuredErrorCategory::DuplicateEntry
    } else if raw_lower.contains("plddt")
        || raw_lower.contains("provenance")
        || raw_lower.contains("b-factor")
        || raw_lower.contains("bfactor")
    {
        StructuredErrorCategory::ProvenanceOrPlddt
    } else if raw_lower.contains("empty")
        || raw_lower.contains("zero ")
        || raw_lower.contains("no rows")
    {
        StructuredErrorCategory::EmptyInput
    } else if raw_lower.contains("header") || raw_lower.contains("column") {
        StructuredErrorCategory::MissingHeaderOrColumns
    } else if raw_lower.contains("sign_mode")
        || raw_lower.contains("sign mode")
        || raw_lower.contains("unsupported mode")
    {
        StructuredErrorCategory::InvalidSignOrMode
    } else if raw_lower.contains("float")
        || raw_lower.contains("integer")
        || raw_lower.contains("finite")
        || raw_lower.contains("numeric")
        || raw_lower.contains("nan")
        || raw_lower.contains("seq_id")
        || raw_lower.contains("ppm")
        || raw_lower.contains("invalid digit")
        || raw_lower.contains("parse")
    {
        StructuredErrorCategory::InvalidNumericValue
    } else if raw_lower.contains("atom")
        || raw_lower.contains("residue")
        || raw_lower.contains("amino")
    {
        StructuredErrorCategory::InvalidAtomOrResidue
    } else if raw_lower.contains("missing") || raw_lower.contains("required") {
        StructuredErrorCategory::MissingRequiredField
    } else if raw_lower.contains("at least")
        || raw_lower.contains("insufficient")
        || raw_lower.contains("too few")
    {
        StructuredErrorCategory::InsufficientData
    } else if raw_lower.contains("failed to read")
        || raw_lower.contains("failed to open")
        || raw_lower.contains("failed to write")
        || raw_lower.contains("no such file")
        || raw_lower.contains("permission denied")
    {
        StructuredErrorCategory::IoFailure
    } else if raw_lower.contains("converge")
        || raw_lower.contains("singular")
        || raw_lower.contains("fit")
        || raw_lower.contains("solver")
    {
        StructuredErrorCategory::FitOrSolverFailure
    } else {
        StructuredErrorCategory::InvalidFormat
    }
}

/// Format an untrusted parser or domain error as a strictly structured message containing ONLY
/// static category labels and optional numeric `(line, col)` locations — ZERO untrusted input
/// substrings are ever echoed (eliminating quote-break and prompt-injection echo vectors).
fn structured_parse_error(kind: &str, raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let line = extract_numeric_location(&lower, &["line", "row"]);
    let col = extract_numeric_location(&lower, &["column", "col", "field"]);
    let cat = classify_structured_error_category(&lower).as_str();
    let msg = match (line, col) {
        (Some(l), Some(c)) => {
            format!("parse error (line {l}, col {c}, kind: {kind}, category: {cat})")
        }
        (Some(l), None) => format!("parse error (line {l}, kind: {kind}, category: {cat})"),
        (None, Some(c)) => format!("parse error (col {c}, kind: {kind}, category: {cat})"),
        (None, None) => format!("parse error (kind: {kind}, category: {cat})"),
    };
    truncate_printable_ascii(&msg, MAX_MCP_ERROR_MESSAGE_CHARS)
}

/// Format a `serde_json::Error` using only line/column and structural category (`<= 160` ASCII
/// chars), never echoing raw untrusted JSON keys or string values into LLM context.
fn sanitize_serde_json_error(prefix: &str, err: &serde_json::Error) -> String {
    let cat = match err.classify() {
        serde_json::error::Category::Io => "I/O",
        serde_json::error::Category::Syntax => "syntax",
        serde_json::error::Category::Data => "schema/type",
        serde_json::error::Category::Eof => "unexpected EOF",
    };
    sanitize_mcp_error_message(&format!(
        "{prefix}: JSON {cat} error at line {}, column {}",
        err.line(),
        err.column()
    ))
}

/// Inspect `fs::symlink_metadata` strictly BEFORE opening any file in MCP tools (`21.W3:P1-13`):
/// rejects FIFOs, Unix domain sockets, character/block devices, directories, and symlinks
/// (`!meta.file_type().is_file()`), and enforces pre-read byte size caps (`<= max_bytes`).
fn validate_regular_file_before_read(
    resolved: &Path,
    display_label: &str,
    max_bytes: u64,
) -> Result<u64, McpCallToolResult> {
    let meta = fs::symlink_metadata(resolved).map_err(|_| {
        McpCallToolResult::domain_error(
            "io_error",
            format!("unable to inspect metadata for '{display_label}'"),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(McpCallToolResult::domain_error(
            "special_file_rejected",
            format!(
                "refusing to read non-regular file '{display_label}' (FIFOs, sockets, devices, directories, and symlinks are forbidden)"
            ),
        ));
    }
    if meta.len() > max_bytes {
        return Err(McpCallToolResult::domain_error(
            "file_too_large",
            format!(
                "file '{display_label}' ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
                meta.len()
            ),
        ));
    }
    Ok(meta.len())
}

/// Validate `symlink_metadata` (`is_file()` & `<= max_bytes`) prior to opening, verify the opened
/// file descriptor metadata, and read bounded raw bytes (`take(max_bytes + 1)`).
fn read_bounded_regular_file_bytes(
    resolved: &Path,
    display_label: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, McpCallToolResult> {
    let est_len = validate_regular_file_before_read(resolved, display_label, max_bytes)?;
    let file = fs::File::open(resolved).map_err(|_| {
        McpCallToolResult::domain_error("io_error", format!("failed to open '{display_label}'"))
    })?;
    let fd_meta = file.metadata().map_err(|_| {
        McpCallToolResult::domain_error(
            "io_error",
            format!("failed to stat open handle for '{display_label}'"),
        )
    })?;
    if !fd_meta.file_type().is_file() {
        return Err(McpCallToolResult::domain_error(
            "special_file_rejected",
            format!("open handle for '{display_label}' is not a regular file"),
        ));
    }
    if fd_meta.len() > max_bytes {
        return Err(McpCallToolResult::domain_error(
            "file_too_large",
            format!(
                "file '{display_label}' ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
                fd_meta.len()
            ),
        ));
    }
    let mut buf = Vec::with_capacity((est_len as usize).min(64 * 1024));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| {
            McpCallToolResult::domain_error("io_error", format!("failed to read '{display_label}'"))
        })?;
    if (buf.len() as u64) > max_bytes {
        return Err(McpCallToolResult::domain_error(
            "file_too_large",
            format!("file '{display_label}' grew beyond maximum allowed size ({max_bytes} bytes)"),
        ));
    }
    Ok(buf)
}

/// Validate `symlink_metadata` (`is_file()` & `<= max_bytes`) prior to opening, verify the opened
/// file descriptor metadata, and read bounded UTF-8 text (`take(max_bytes + 1)`).
fn read_bounded_regular_file_to_string(
    resolved: &Path,
    display_label: &str,
    max_bytes: u64,
) -> Result<String, McpCallToolResult> {
    let buf = read_bounded_regular_file_bytes(resolved, display_label, max_bytes)?;
    String::from_utf8(buf).map_err(|_| {
        McpCallToolResult::domain_error(
            "encoding_error",
            format!("file '{display_label}' is not valid UTF-8 text"),
        )
    })
}

// ============================================================================
// JSON-RPC 2.0 & MCP Wire Types
// ============================================================================

/// Structured JSON-RPC 2.0 error payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Outbound JSON-RPC 2.0 response envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn success(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn error(id: Value, code: i32, message: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data,
            }),
        }
    }

    pub fn from_rpc_error(id: Value, err: JsonRpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: None,
            error: Some(err),
        }
    }
}

/// Embedded resource payload inside MCP `resources/read` or multimodal tool results.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceContents {
    pub uri: String,
    #[serde(rename = "mimeType", skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
}

/// Multimodal MCP content block (`text`, `image`, or `resource`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum McpContentBlock {
    Text {
        text: String,
    },
    Image {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
    Resource {
        resource: McpResourceContents,
    },
}

impl McpContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn image_png_base64(base64_data: impl Into<String>) -> Self {
        Self::Image {
            data: base64_data.into(),
            mime_type: "image/png".to_string(),
        }
    }

    /// Encode an 8-bit RGBA framebuffer directly into an MCP `image/png` content block.
    pub fn image_png_from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Self, String> {
        let png = encode_rgba_png(width, height, rgba)?;
        Ok(Self::image_png_base64(encode_base64(&png)))
    }
}

/// MCP tool safety annotations (`2025-03-26` / `2024-11-05` compatible).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolAnnotations {
    pub title: String,
    #[serde(rename = "readOnlyHint")]
    pub read_only_hint: bool,
    #[serde(rename = "destructiveHint")]
    pub destructive_hint: bool,
    #[serde(rename = "idempotentHint")]
    pub idempotent_hint: bool,
    #[serde(rename = "openWorldHint")]
    pub open_world_hint: bool,
}

/// MCP `tools/list` entry with JSON Schema input validation metadata and safety hints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpToolDescriptor {
    pub name: String,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
    pub annotations: McpToolAnnotations,
}

/// MCP `tools/call` result envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpCallToolResult {
    pub content: Vec<McpContentBlock>,
    #[serde(rename = "isError", skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(rename = "structuredContent", skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
}

impl McpCallToolResult {
    pub fn ok_json(summary_payload: &Value) -> Self {
        match serde_json::to_string_pretty(summary_payload) {
            Ok(pretty) => Self {
                content: vec![McpContentBlock::text(pretty)],
                is_error: Some(false),
                structured_content: Some(summary_payload.clone()),
            },
            Err(e) => Self::domain_error(
                "serialization_error",
                format!("failed to serialize tool JSON payload: {e}"),
            ),
        }
    }

    pub fn domain_error(kind: &str, message: impl Into<String>) -> Self {
        let raw_msg = message.into();
        let msg = sanitize_mcp_error_message(&raw_msg);
        Self {
            content: vec![McpContentBlock::text(format!("[MCP {kind}]: {msg}"))],
            is_error: Some(true),
            structured_content: Some(json!({
                "error": {
                    "kind": kind,
                    "message": msg,
                }
            })),
        }
    }
}

/// MCP `resources/list` descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceDescriptor {
    pub uri: String,
    pub name: String,
    pub description: String,
    #[serde(rename = "mimeType")]
    pub mime_type: String,
}

/// Argument metadata for a guided spectroscopist MCP prompt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptArgument {
    pub name: String,
    pub description: String,
    pub required: bool,
}

/// MCP `prompts/list` descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptDescriptor {
    pub name: String,
    pub description: String,
    pub arguments: Vec<McpPromptArgument>,
}

/// Individual message returned by `prompts/get`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptMessage {
    pub role: String,
    pub content: McpContentBlock,
}

/// MCP `prompts/get` result payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpGetPromptResult {
    pub description: String,
    pub messages: Vec<McpPromptMessage>,
}

// ============================================================================
// Core MCP Server State & Synchronous Request Dispatcher (`T15.1`)
// ============================================================================

/// Telemetry counters returned when `run_mcp_stdio_loop` reaches EOF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpLoopStats {
    pub frames_read: usize,
    pub responses_written: usize,
    pub notifications_handled: usize,
}

/// Summary of a picked 1D or 2D NMR peak inside an [`ActiveRegionSelection`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionPeakSummary {
    pub ppm: f64,
    pub f1_ppm: Option<f64>,
    pub intensity: f64,
    pub snr: Option<f64>,
    pub fwhm_hz: Option<f64>,
    pub label: String,
}

/// Summary of a fitted multiplet inside an [`ActiveRegionSelection`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionMultipletSummary {
    pub label: String,
    pub center_ppm: f64,
    pub multiplicity: String,
    #[serde(default)]
    pub fit_model: Option<crate::qm_multiplet::MultipletFitModel>,
    pub couplings_hz: Vec<f64>,
    pub fwhm_hz: Option<f64>,
    pub rms_residual: Option<f64>,
    pub r_squared: Option<f64>,
    pub integral: Option<f64>,
}

impl RegionMultipletSummary {
    /// Convert a [`QmFitResult`] from `nmr_core::qm_multiplet` into a concise region summary,
    /// preserving `fit_model` (`"qm"` vs `"first_order"`) and grouped/signed scalar couplings.
    pub fn from_qm_fit_result(
        label: impl Into<String>,
        multiplicity: impl Into<String>,
        fit: &QmFitResult,
    ) -> Self {
        let active_shifts: Vec<f64> = fit
            .fitted_system
            .spins
            .iter()
            .filter(|s| s.active && !s.fixed_shift)
            .map(|s| s.shift_ppm)
            .collect();
        let center_ppm = if !active_shifts.is_empty() {
            active_shifts.iter().sum::<f64>() / (active_shifts.len() as f64)
        } else if !fit.fitted_system.spins.is_empty() {
            fit.fitted_system
                .spins
                .iter()
                .map(|s| s.shift_ppm)
                .sum::<f64>()
                / (fit.fitted_system.spins.len() as f64)
        } else {
            0.0
        };
        let couplings_hz = fit
            .grouped_couplings()
            .into_iter()
            .map(|g| {
                if g.is_first_order {
                    g.j_hz.abs()
                } else {
                    g.j_hz
                }
            })
            .collect();
        Self {
            label: label.into(),
            center_ppm,
            multiplicity: multiplicity.into(),
            fit_model: Some(fit.fit_model),
            couplings_hz,
            fwhm_hz: Some(fit.lineshape.fwhm_hz),
            rms_residual: Some(fit.rms_residual),
            r_squared: Some(fit.r_squared),
            integral: None,
        }
    }

    /// Convert this region multiplet summary into an [`EvidenceGraph`] [`MultipletFitSummary`].
    pub fn to_multiplet_fit_summary(&self) -> MultipletFitSummary {
        let multiplicity = match self.fit_model {
            Some(crate::qm_multiplet::MultipletFitModel::FirstOrder)
                if !self
                    .multiplicity
                    .to_ascii_lowercase()
                    .contains("first-order") =>
            {
                format!("First-order {}", self.multiplicity)
            }
            _ => self.multiplicity.clone(),
        };
        MultipletFitSummary {
            multiplicity,
            couplings_hz: self.couplings_hz.clone(),
            fwhm_hz: self.fwhm_hz,
            rms_residual: self.rms_residual,
            r_squared: self.r_squared,
            integral: self.integral,
        }
    }
}

/// Interactive 1D/2D spectral region-lasso selection synchronized between the UI canvas and MCP
/// tools (`T30.6`, 100% `wasm32-unknown-unknown` compatible).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveRegionSelection {
    pub experiment: ExperimentKind,
    pub experiment_label: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub f1_lo_ppm: Option<f64>,
    pub f1_hi_ppm: Option<f64>,
    pub point_count: usize,
    pub rms_residual: Option<f64>,
    pub max_abs_residual: Option<f64>,
    pub nearby_peaks: Vec<RegionPeakSummary>,
    pub fitted_multiplets: Vec<RegionMultipletSummary>,
    pub linked_observation_ids: Vec<String>,
    pub linked_resonance_ids: Vec<String>,
    pub linked_target_ids: Vec<String>,
    pub linked_alternative_set_ids: Vec<String>,
    pub summary_markdown: Option<String>,
}

impl Default for ActiveRegionSelection {
    fn default() -> Self {
        Self {
            experiment: ExperimentKind::H1,
            experiment_label: "1H".to_string(),
            lo_ppm: 0.0,
            hi_ppm: 0.0,
            f1_lo_ppm: None,
            f1_hi_ppm: None,
            point_count: 0,
            rms_residual: None,
            max_abs_residual: None,
            nearby_peaks: Vec::new(),
            fitted_multiplets: Vec::new(),
            linked_observation_ids: Vec::new(),
            linked_resonance_ids: Vec::new(),
            linked_target_ids: Vec::new(),
            linked_alternative_set_ids: Vec::new(),
            summary_markdown: None,
        }
    }
}

impl ActiveRegionSelection {
    /// Construct a 1D [`ActiveRegionSelection`] with auto-ordered F2 bounds (`lo_ppm <= hi_ppm`).
    pub fn new(
        experiment: ExperimentKind,
        experiment_label: impl Into<String>,
        a_ppm: f64,
        b_ppm: f64,
    ) -> Self {
        let (lo_ppm, hi_ppm) = order_ppm_pair(a_ppm, b_ppm);
        Self {
            experiment,
            experiment_label: experiment_label.into(),
            lo_ppm,
            hi_ppm,
            ..Self::default()
        }
    }

    /// Return ordered F2 bounds `(lo_ppm, hi_ppm)` with `lo <= hi`.
    pub fn ordered_f2_bounds(&self) -> (f64, f64) {
        order_ppm_pair(self.lo_ppm, self.hi_ppm)
    }

    /// Return ordered optional 2D F1 bounds `(f1_lo_ppm, f1_hi_ppm)` when both are present.
    pub fn ordered_f1_bounds(&self) -> Option<(f64, f64)> {
        match (self.f1_lo_ppm, self.f1_hi_ppm) {
            (Some(a), Some(b)) => Some(order_ppm_pair(a, b)),
            _ => None,
        }
    }

    /// Return `true` when both 2D F1 bounds are populated.
    pub fn is_2d(&self) -> bool {
        self.f1_lo_ppm.is_some() && self.f1_hi_ppm.is_some()
    }

    /// Return a copy with ordered F2 and F1 ppm windows.
    pub fn canonicalized(mut self) -> Self {
        let (lo, hi) = self.ordered_f2_bounds();
        self.lo_ppm = lo;
        self.hi_ppm = hi;
        if let Some((f1_lo, f1_hi)) = self.ordered_f1_bounds() {
            self.f1_lo_ppm = Some(f1_lo);
            self.f1_hi_ppm = Some(f1_hi);
        }
        self
    }

    /// Fail-closed validation of coordinate finiteness, window ordering, and residual bounds.
    pub fn validate(&self) -> Result<(), String> {
        if !self.lo_ppm.is_finite() || !self.hi_ppm.is_finite() {
            return Err("selection F2 ppm bounds must be finite".to_string());
        }
        if self.lo_ppm > self.hi_ppm {
            return Err(format!(
                "selection lo_ppm ({}) must be <= hi_ppm ({})",
                self.lo_ppm, self.hi_ppm
            ));
        }
        match (self.f1_lo_ppm, self.f1_hi_ppm) {
            (Some(a), Some(b)) => {
                if !a.is_finite() || !b.is_finite() {
                    return Err("selection F1 ppm bounds must be finite".to_string());
                }
                if a > b {
                    return Err(format!(
                        "selection f1_lo_ppm ({a}) must be <= f1_hi_ppm ({b})"
                    ));
                }
            }
            (None, None) => {}
            _ => {
                return Err(
                    "selection f1_lo_ppm and f1_hi_ppm must either both be set or both be None"
                        .to_string(),
                );
            }
        }
        if let Some(rms) = self.rms_residual {
            if !rms.is_finite() || rms < 0.0 {
                return Err("rms_residual must be finite and >= 0".to_string());
            }
        }
        if let Some(max_res) = self.max_abs_residual {
            if !max_res.is_finite() || max_res < 0.0 {
                return Err("max_abs_residual must be finite and >= 0".to_string());
            }
        }
        for (idx, pk) in self.nearby_peaks.iter().enumerate() {
            if !pk.ppm.is_finite()
                || !pk.intensity.is_finite()
                || pk.f1_ppm.is_some_and(|v| !v.is_finite())
                || pk.snr.is_some_and(|v| !v.is_finite() || v < 0.0)
                || pk.fwhm_hz.is_some_and(|v| !v.is_finite() || v <= 0.0)
            {
                return Err(format!(
                    "nearby_peaks[{idx}] contains invalid numeric values"
                ));
            }
        }
        for (idx, mult) in self.fitted_multiplets.iter().enumerate() {
            if !mult.center_ppm.is_finite()
                || mult.couplings_hz.iter().any(|j| !j.is_finite())
                || mult.fwhm_hz.is_some_and(|w| !w.is_finite() || w <= 0.0)
                || mult.rms_residual.is_some_and(|r| !r.is_finite() || r < 0.0)
                || mult.r_squared.is_some_and(|r| !r.is_finite())
                || mult.integral.is_some_and(|i| !i.is_finite() || i < 0.0)
            {
                return Err(format!(
                    "fitted_multiplets[{idx}] contains invalid numeric values"
                ));
            }
        }
        Ok(())
    }

    /// Deserialize an [`ActiveRegionSelection`] from a JSON value.
    pub fn from_json_value(val: &Value) -> Result<Self, String> {
        let sel: Self = serde_json::from_value(val.clone())
            .map_err(|e| sanitize_serde_json_error("invalid ActiveRegionSelection", &e))?;
        sel.validate()?;
        Ok(sel)
    }

    /// Serialize this [`ActiveRegionSelection`] into a JSON value.
    pub fn to_json_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Live UI region-lasso and cross-spectrum evidence snapshot bridged into MCP (`T30.6`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct McpUiSnapshot {
    pub active_selection: Option<ActiveRegionSelection>,
    pub evidence_graph: Option<EvidenceGraph>,
}

impl McpUiSnapshot {
    /// Construct an empty [`McpUiSnapshot`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach an optional [`ActiveRegionSelection`].
    pub fn with_active_selection(mut self, selection: Option<ActiveRegionSelection>) -> Self {
        self.active_selection = selection;
        self
    }

    /// Attach an optional [`EvidenceGraph`].
    pub fn with_evidence_graph(mut self, graph: Option<EvidenceGraph>) -> Self {
        self.evidence_graph = graph;
        self
    }

    /// Replace the active region selection.
    pub fn set_active_selection(&mut self, selection: Option<ActiveRegionSelection>) {
        self.active_selection = selection;
    }

    /// Replace the evidence graph.
    pub fn set_evidence_graph(&mut self, graph: Option<EvidenceGraph>) {
        self.evidence_graph = graph;
    }

    /// Ensure an [`EvidenceGraph`] is present and return a mutable reference to it.
    pub fn ensure_evidence_graph_mut(&mut self) -> &mut EvidenceGraph {
        self.evidence_graph
            .get_or_insert_with(EvidenceGraph::default)
    }
}

/// Subset of [`EvidenceGraph`] entries overlapping or linked to an [`ActiveRegionSelection`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlappingEvidenceEntries {
    pub observations: Vec<SpectralObservation>,
    pub resonances: Vec<ResonanceEntity>,
    pub targets: Vec<MolecularTargetAlias>,
    pub links: Vec<AssignmentLink>,
    pub alternative_sets: Vec<AssignmentAlternativeSet>,
}

type MolecularTargetAlias = crate::evidence_graph::MolecularTarget;

fn order_ppm_pair(a: f64, b: f64) -> (f64, f64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn sanitize_prompt_text(raw: &str) -> String {
    raw.chars()
        .filter(|&c| c != '\r' && !is_forbidden_output_char(c))
        .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

fn experiment_kind_label(kind: &ExperimentKind) -> String {
    match kind {
        ExperimentKind::H1 => "1H".to_string(),
        ExperimentKind::C13 => "13C".to_string(),
        ExperimentKind::Hsqc => "HSQC".to_string(),
        ExperimentKind::Hmbc => "HMBC".to_string(),
        ExperimentKind::Cosy => "COSY".to_string(),
        ExperimentKind::Noesy => "NOESY".to_string(),
        ExperimentKind::Tocsy => "TOCSY".to_string(),
        ExperimentKind::Dept135 => "DEPT-135".to_string(),
        ExperimentKind::Other(lbl) => sanitize_prompt_text(lbl),
    }
}

fn evidence_nucleus_label(nuc: &EvidenceNucleus) -> String {
    match nuc {
        EvidenceNucleus::H1 => "1H".to_string(),
        EvidenceNucleus::C13 => "13C".to_string(),
        EvidenceNucleus::N15 => "15N".to_string(),
        EvidenceNucleus::P31 => "31P".to_string(),
        EvidenceNucleus::F19 => "19F".to_string(),
        EvidenceNucleus::B11 => "11B".to_string(),
        EvidenceNucleus::Si29 => "29Si".to_string(),
        EvidenceNucleus::Other(lbl) => sanitize_prompt_text(lbl),
    }
}

fn is_carbon_1d_experiment(kind: &ExperimentKind) -> bool {
    matches!(kind, ExperimentKind::C13 | ExperimentKind::Dept135)
}

fn is_1d_experiment_compatible(sel: &ExperimentKind, obs: &ExperimentKind) -> bool {
    if sel == obs {
        return true;
    }
    if is_carbon_1d_experiment(sel) && is_carbon_1d_experiment(obs) {
        return true;
    }
    false
}

fn is_2d_experiment(kind: &ExperimentKind) -> bool {
    matches!(
        kind,
        ExperimentKind::Hsqc
            | ExperimentKind::Hmbc
            | ExperimentKind::Cosy
            | ExperimentKind::Noesy
            | ExperimentKind::Tocsy
    )
}

fn ranges_overlap(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> bool {
    let (alo, ahi) = order_ppm_pair(a_lo, a_hi);
    let (blo, bhi) = order_ppm_pair(b_lo, b_hi);
    ahi >= blo && alo <= bhi
}

fn observation_overlaps_selection(
    obs: &SpectralObservation,
    sel: &ActiveRegionSelection,
    f2_lo: f64,
    f2_hi: f64,
    f1_win: Option<(f64, f64)>,
) -> bool {
    match obs.anchor {
        SpectralAnchor::Point1D {
            ppm,
            lo_ppm,
            hi_ppm,
        } => {
            if !is_1d_experiment_compatible(&sel.experiment, &obs.experiment)
                && !is_2d_experiment(&sel.experiment)
            {
                return false;
            }
            if is_carbon_1d_experiment(&obs.experiment) && sel.experiment == ExperimentKind::H1 {
                return false;
            }
            if obs.experiment == ExperimentKind::H1 && is_carbon_1d_experiment(&sel.experiment) {
                return false;
            }
            (ppm >= f2_lo && ppm <= f2_hi) || ranges_overlap(lo_ppm, hi_ppm, f2_lo, f2_hi)
        }
        SpectralAnchor::Region1D { lo_ppm, hi_ppm } => {
            if !is_1d_experiment_compatible(&sel.experiment, &obs.experiment)
                && !is_2d_experiment(&sel.experiment)
            {
                return false;
            }
            ranges_overlap(lo_ppm, hi_ppm, f2_lo, f2_hi)
        }
        SpectralAnchor::CrossPeak2D {
            f2_ppm,
            f1_ppm,
            f2_tol_ppm,
            f1_tol_ppm,
        } => {
            let f2_tol = f2_tol_ppm.abs();
            let f1_tol = f1_tol_ppm.abs();
            if let Some((f1_lo, f1_hi)) = f1_win {
                ranges_overlap(f2_ppm - f2_tol, f2_ppm + f2_tol, f2_lo, f2_hi)
                    && ranges_overlap(f1_ppm - f1_tol, f1_ppm + f1_tol, f1_lo, f1_hi)
            } else if is_carbon_1d_experiment(&sel.experiment)
                && matches!(obs.experiment, ExperimentKind::Hsqc | ExperimentKind::Hmbc)
            {
                ranges_overlap(f1_ppm - f1_tol, f1_ppm + f1_tol, f2_lo, f2_hi)
            } else {
                ranges_overlap(f2_ppm - f2_tol, f2_ppm + f2_tol, f2_lo, f2_hi)
            }
        }
    }
}

fn resonance_overlaps_selection(
    res: &ResonanceEntity,
    sel: &ActiveRegionSelection,
    f2_lo: f64,
    f2_hi: f64,
    f1_win: Option<(f64, f64)>,
) -> bool {
    let in_f2 = res.shift_ppm >= f2_lo && res.shift_ppm <= f2_hi;
    let in_f1 = f1_win.is_some_and(|(lo, hi)| res.shift_ppm >= lo && res.shift_ppm <= hi);
    match (&sel.experiment, &res.nucleus) {
        (ExperimentKind::H1, EvidenceNucleus::H1) => in_f2,
        (ExperimentKind::C13 | ExperimentKind::Dept135, EvidenceNucleus::C13) => in_f2,
        (ExperimentKind::Hsqc | ExperimentKind::Hmbc, EvidenceNucleus::H1) => in_f2,
        (ExperimentKind::Hsqc | ExperimentKind::Hmbc, EvidenceNucleus::C13) => in_f1 || in_f2,
        (
            ExperimentKind::Cosy | ExperimentKind::Noesy | ExperimentKind::Tocsy,
            EvidenceNucleus::H1,
        ) => in_f2 || in_f1,
        (ExperimentKind::Other(_), _) => in_f2 || in_f1,
        _ => false,
    }
}

/// Query all [`EvidenceGraph`] observations, resonances, targets, links, and swap sets
/// overlapping or explicitly linked to `selection`.
pub fn query_overlapping_evidence(
    selection: &ActiveRegionSelection,
    graph: &EvidenceGraph,
    ppm_margin: f64,
    include_unlinked_observations: bool,
) -> OverlappingEvidenceEntries {
    let margin = if ppm_margin.is_finite() && ppm_margin > 0.0 {
        ppm_margin
    } else {
        0.0
    };
    let (raw_f2_lo, raw_f2_hi) = selection.ordered_f2_bounds();
    let (f2_lo, f2_hi) = (raw_f2_lo - margin, raw_f2_hi + margin);
    let f1_win = selection
        .ordered_f1_bounds()
        .map(|(lo, hi)| (lo - margin, hi + margin));

    let linked_obs_set: BTreeSet<&str> = selection
        .linked_observation_ids
        .iter()
        .map(String::as_str)
        .collect();
    let linked_res_set: BTreeSet<&str> = selection
        .linked_resonance_ids
        .iter()
        .map(String::as_str)
        .collect();
    let linked_tgt_set: BTreeSet<&str> = selection
        .linked_target_ids
        .iter()
        .map(String::as_str)
        .collect();
    let linked_alt_set: BTreeSet<&str> = selection
        .linked_alternative_set_ids
        .iter()
        .map(String::as_str)
        .collect();

    let mut obs_ids: BTreeSet<String> = BTreeSet::new();
    let mut observations = Vec::new();
    for obs in &graph.observations {
        let explicit = linked_obs_set.contains(obs.id.as_str());
        let overlaps = observation_overlaps_selection(obs, selection, f2_lo, f2_hi, f1_win);
        if explicit || overlaps {
            if !explicit
                && !include_unlinked_observations
                && graph.targets_for_observation(&obs.id).is_empty()
            {
                continue;
            }
            obs_ids.insert(obs.id.clone());
            observations.push(obs.clone());
        }
    }

    let mut res_ids: BTreeSet<String> = BTreeSet::new();
    for obs in &observations {
        for rid in &obs.assigned_resonance_ids {
            res_ids.insert(rid.clone());
        }
    }
    for res in &graph.resonances {
        if linked_res_set.contains(res.id.as_str())
            || res.observation_ids.iter().any(|oid| obs_ids.contains(oid))
            || resonance_overlaps_selection(res, selection, f2_lo, f2_hi, f1_win)
        {
            res_ids.insert(res.id.clone());
        }
    }
    let resonances: Vec<ResonanceEntity> = graph
        .resonances
        .iter()
        .filter(|r| res_ids.contains(&r.id))
        .cloned()
        .collect();

    let mut tgt_ids: BTreeSet<String> = linked_tgt_set.iter().map(|s| (*s).to_string()).collect();
    let mut links = Vec::new();
    for link in &graph.links {
        if res_ids.contains(&link.resonance_id) || linked_tgt_set.contains(link.target_id.as_str())
        {
            tgt_ids.insert(link.target_id.clone());
            links.push(link.clone());
        }
    }

    let mut alternative_sets = Vec::new();
    for alt in &graph.alternative_sets {
        let explicit = linked_alt_set.contains(alt.id.as_str());
        let touches = alt.candidates.iter().any(|cand| {
            cand.pairings
                .iter()
                .any(|p| res_ids.contains(&p.resonance_id) || tgt_ids.contains(&p.target_id))
        });
        if explicit || touches {
            for cand in &alt.candidates {
                for p in &cand.pairings {
                    tgt_ids.insert(p.target_id.clone());
                }
            }
            alternative_sets.push(alt.clone());
        }
    }

    let targets: Vec<MolecularTargetAlias> = graph
        .targets
        .iter()
        .filter(|t| tgt_ids.contains(&t.id))
        .cloned()
        .collect();

    OverlappingEvidenceEntries {
        observations,
        resonances,
        targets,
        links,
        alternative_sets,
    }
}

/// Format a deterministic, prompt-ready Markdown summary of an [`ActiveRegionSelection`]
/// enriched with optional [`EvidenceGraph`] context (`T30.6`).
pub fn format_selection_context_prompt(
    selection: &ActiveRegionSelection,
    evidence_graph: Option<&EvidenceGraph>,
) -> String {
    use std::fmt::Write as _;

    let (f2_lo, f2_hi) = selection.ordered_f2_bounds();
    let exp_kind_str = experiment_kind_label(&selection.experiment);
    let exp_lbl_clean = sanitize_prompt_text(&selection.experiment_label);
    let exp_display = if exp_lbl_clean.is_empty() || exp_lbl_clean == exp_kind_str {
        exp_kind_str.clone()
    } else {
        format!("{exp_lbl_clean} ({exp_kind_str})")
    };

    let mut md = String::new();
    let _ = writeln!(md, "### Active NMR Region Selection");
    let _ = writeln!(md, "- **Experiment**: {exp_display}");
    let _ = writeln!(
        md,
        "- **F2 Window**: {f2_hi:.4} to {f2_lo:.4} ppm ({} pts)",
        selection.point_count
    );
    if let Some((f1_lo, f1_hi)) = selection.ordered_f1_bounds() {
        let _ = writeln!(md, "- **F1 Window**: {f1_hi:.3} to {f1_lo:.3} ppm");
    }
    if selection.rms_residual.is_some() || selection.max_abs_residual.is_some() {
        let rms_s = selection
            .rms_residual
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.6}"));
        let max_s = selection
            .max_abs_residual
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.6}"));
        let _ = writeln!(
            md,
            "- **Residual Diagnostics**: RMS = {rms_s}, Max |res| = {max_s}"
        );
    }

    if !selection.nearby_peaks.is_empty() {
        let mut peaks = selection.nearby_peaks.clone();
        peaks.sort_by(|a, b| b.ppm.total_cmp(&a.ppm).then_with(|| a.label.cmp(&b.label)));
        let _ = writeln!(md, "\n#### Nearby Peaks ({})", peaks.len());
        for pk in &peaks {
            let lbl = sanitize_prompt_text(&pk.label);
            let lbl_part = if lbl.is_empty() {
                String::new()
            } else {
                format!(" [{lbl}]")
            };
            let f1_part = pk
                .f1_ppm
                .map_or_else(String::new, |v| format!(", F1={v:.2} ppm"));
            let snr_part = pk.snr.map_or_else(String::new, |v| format!(", SNR={v:.1}"));
            let fwhm_part = pk
                .fwhm_hz
                .map_or_else(String::new, |v| format!(", FWHM={v:.2} Hz"));
            let _ = writeln!(
                md,
                "- {:.4} ppm{f1_part}: intensity={:.4}{snr_part}{fwhm_part}{lbl_part}",
                pk.ppm, pk.intensity
            );
        }
    }

    if !selection.fitted_multiplets.is_empty() {
        let mut multiplets = selection.fitted_multiplets.clone();
        multiplets.sort_by(|a, b| {
            b.center_ppm
                .total_cmp(&a.center_ppm)
                .then_with(|| a.label.cmp(&b.label))
        });
        let _ = writeln!(
            md,
            "\n#### Signed-J Fitted Multiplets ({})",
            multiplets.len()
        );
        for m in &multiplets {
            let lbl = sanitize_prompt_text(&m.label);
            let mult = sanitize_prompt_text(&m.multiplicity);
            let mult_tag = if mult.is_empty() {
                "m".to_string()
            } else {
                mult
            };
            let j_str = if m.couplings_hz.is_empty() {
                "none".to_string()
            } else {
                m.couplings_hz
                    .iter()
                    .map(|j| format!("{j:+.2} Hz"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let mut extras = Vec::new();
            if let Some(fwhm) = m.fwhm_hz {
                extras.push(format!("FWHM={fwhm:.2} Hz"));
            }
            if let Some(r2) = m.r_squared {
                extras.push(format!("R^2={r2:.5}"));
            }
            if let Some(rms) = m.rms_residual {
                extras.push(format!("RMS={rms:.5}"));
            }
            if let Some(integ) = m.integral {
                extras.push(format!("integral={integ:.2}"));
            }
            let extra_str = if extras.is_empty() {
                String::new()
            } else {
                format!(" ({})", extras.join(", "))
            };
            let _ = writeln!(
                md,
                "- **{lbl}** @ {:.4} ppm ({mult_tag}): J = [{j_str}]{extra_str}",
                m.center_ppm
            );
        }
    }

    if let Some(graph) = evidence_graph {
        let overlap = query_overlapping_evidence(selection, graph, 0.0, true);
        let _ = writeln!(md, "\n#### Cross-Spectrum EvidenceGraph Context");
        if let Some(ref sl) = graph.structure_label {
            let clean = sanitize_prompt_text(sl);
            if !clean.is_empty() {
                let _ = writeln!(md, "- **Structure**: {clean}");
            }
        }
        if let Some(ref smi) = graph.canonical_smiles {
            let clean = sanitize_prompt_text(smi);
            if !clean.is_empty() {
                let _ = writeln!(md, "- **SMILES**: `{clean}`");
            }
        }
        let _ = writeln!(
            md,
            "- **Overlapping Entities**: {} observation(s), {} resonance(s), {} target(s), {} link(s), {} swap set(s)",
            overlap.observations.len(),
            overlap.resonances.len(),
            overlap.targets.len(),
            overlap.links.len(),
            overlap.alternative_sets.len()
        );
        for obs in &overlap.observations {
            let anchor_str = match obs.anchor {
                SpectralAnchor::Point1D { ppm, .. } => format!("{ppm:.4} ppm"),
                SpectralAnchor::Region1D { lo_ppm, hi_ppm } => {
                    format!("{hi_ppm:.4}..{lo_ppm:.4} ppm")
                }
                SpectralAnchor::CrossPeak2D { f2_ppm, f1_ppm, .. } => {
                    format!("F2={f2_ppm:.3}, F1={f1_ppm:.2} ppm")
                }
            };
            let obs_note = sanitize_prompt_text(&obs.notes);
            let note_suffix = if obs_note.is_empty() {
                String::new()
            } else {
                format!(" - {obs_note}")
            };
            let _ = writeln!(
                md,
                "  - Observation `{}` [{}] @ {anchor_str}{note_suffix}",
                sanitize_prompt_text(&obs.id),
                experiment_kind_label(&obs.experiment)
            );
        }
        for res in &overlap.resonances {
            let _ = writeln!(
                md,
                "  - Resonance `{}` ({}, {:.4} ppm): {}",
                sanitize_prompt_text(&res.id),
                evidence_nucleus_label(&res.nucleus),
                res.shift_ppm,
                sanitize_prompt_text(&res.label)
            );
        }
        for link in &overlap.links {
            let mode_str = match link.mode {
                AssignmentMode::Exact => "Exact",
                AssignmentMode::Collective => "Collective",
                AssignmentMode::Ambiguous => "Ambiguous",
            };
            let lock_str = if link.locked { ", locked" } else { "" };
            let rat = sanitize_prompt_text(&link.rationale);
            let rat_suffix = if rat.is_empty() {
                String::new()
            } else {
                format!(" ({rat})")
            };
            let _ = writeln!(
                md,
                "  - Link `{}`: `{}` -> `{}` [{mode_str}, conf={:.2}{lock_str}]{rat_suffix}",
                sanitize_prompt_text(&link.id),
                sanitize_prompt_text(&link.resonance_id),
                sanitize_prompt_text(&link.target_id),
                link.confidence
            );
        }
        for tgt in &overlap.targets {
            let _ = writeln!(
                md,
                "  - Target `{}` ({}) [SDF atoms {:?}]",
                sanitize_prompt_text(&tgt.id),
                sanitize_prompt_text(&tgt.label),
                tgt.sdf_atom_numbers
            );
        }
        for alt in &overlap.alternative_sets {
            let _ = writeln!(
                md,
                "  - Swap Set `{}` ({}): {} candidates",
                sanitize_prompt_text(&alt.id),
                sanitize_prompt_text(&alt.label),
                alt.candidates.len()
            );
            for cand in &alt.candidates {
                let prob_str = cand
                    .posterior_prob
                    .map_or_else(String::new, |p| format!(" p={p:.2}"));
                let pairs_str = cand
                    .pairings
                    .iter()
                    .map(|p| {
                        format!(
                            "{}->{}",
                            sanitize_prompt_text(&p.resonance_id),
                            sanitize_prompt_text(&p.target_id)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let _ = writeln!(
                    md,
                    "    - `{}`{prob_str}: [{pairs_str}]",
                    sanitize_prompt_text(&cand.candidate_id)
                );
            }
        }
    } else {
        let mut all_ids = Vec::new();
        if !selection.linked_observation_ids.is_empty() {
            let ids: BTreeSet<&str> = selection
                .linked_observation_ids
                .iter()
                .map(String::as_str)
                .collect();
            all_ids.push(format!(
                "observations=[{}]",
                ids.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
        if !selection.linked_resonance_ids.is_empty() {
            let ids: BTreeSet<&str> = selection
                .linked_resonance_ids
                .iter()
                .map(String::as_str)
                .collect();
            all_ids.push(format!(
                "resonances=[{}]",
                ids.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
        if !selection.linked_target_ids.is_empty() {
            let ids: BTreeSet<&str> = selection
                .linked_target_ids
                .iter()
                .map(String::as_str)
                .collect();
            all_ids.push(format!(
                "targets=[{}]",
                ids.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
        if !selection.linked_alternative_set_ids.is_empty() {
            let ids: BTreeSet<&str> = selection
                .linked_alternative_set_ids
                .iter()
                .map(String::as_str)
                .collect();
            all_ids.push(format!(
                "swap_sets=[{}]",
                ids.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
        if !all_ids.is_empty() {
            let _ = writeln!(md, "\n#### Linked Evidence IDs");
            let _ = writeln!(md, "- {}", all_ids.join("; "));
        }
    }

    md
}

fn parse_experiment_kind_str(raw: &str) -> Result<ExperimentKind, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(is_forbidden_output_char) {
        return Err("experiment must be a non-empty printable string".to_string());
    }
    let norm: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "h1" | "1h" | "proton" => Ok(ExperimentKind::H1),
        "c13" | "13c" | "carbon" => Ok(ExperimentKind::C13),
        "hsqc" | "1h13chsqc" | "hsqced" => Ok(ExperimentKind::Hsqc),
        "hmbc" | "1h13chmbc" => Ok(ExperimentKind::Hmbc),
        "cosy" | "1h1hcosy" => Ok(ExperimentKind::Cosy),
        "noesy" | "roesy" => Ok(ExperimentKind::Noesy),
        "tocsy" => Ok(ExperimentKind::Tocsy),
        "dept135" => Ok(ExperimentKind::Dept135),
        _ => Ok(ExperimentKind::Other(trimmed.to_string())),
    }
}

fn parse_evidence_nucleus_str(raw: &str) -> Result<EvidenceNucleus, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(is_forbidden_output_char) {
        return Err("nucleus must be a non-empty printable string".to_string());
    }
    let norm: String = trimmed
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "h1" | "1h" => Ok(EvidenceNucleus::H1),
        "c13" | "13c" => Ok(EvidenceNucleus::C13),
        "n15" | "15n" => Ok(EvidenceNucleus::N15),
        "p31" | "31p" => Ok(EvidenceNucleus::P31),
        "f19" | "19f" => Ok(EvidenceNucleus::F19),
        _ => Ok(EvidenceNucleus::Other(trimmed.to_string())),
    }
}

fn parse_assignment_mode_str(raw: &str) -> Result<AssignmentMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "exact" => Ok(AssignmentMode::Exact),
        "collective" => Ok(AssignmentMode::Collective),
        "ambiguous" => Ok(AssignmentMode::Ambiguous),
        other => Err(format!(
            "unsupported assignment mode '{other}' (expected 'exact', 'collective', or 'ambiguous')"
        )),
    }
}

fn validate_nonempty_clean_id(raw: &str, field: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("'{field}' must not be empty"));
    }
    if trimmed.chars().any(is_forbidden_output_char) {
        return Err(format!("'{field}' contains forbidden control characters"));
    }
    Ok(trimmed.to_string())
}

fn clean_optional_text_field(raw: &str, field: &str) -> Result<String, String> {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "");
    if normalized.chars().any(is_forbidden_output_char) {
        return Err(format!("'{field}' contains forbidden control characters"));
    }
    Ok(normalized)
}

fn evidence_graph_error_to_tool_result(err: &EvidenceGraphError) -> McpCallToolResult {
    let kind = match err.code.as_str() {
        "EXACT_VS_ALTERNATIVE_CONFLICT" => "evidence_graph_conflict",
        "DANGLING_RESONANCE_REF" | "DANGLING_TARGET_REF" | "DANGLING_OBSERVATION_REF" => {
            "dangling_reference"
        }
        _ => "evidence_graph_validation_error",
    };
    McpCallToolResult::domain_error(kind, format!("[{}] {}", err.code, err.message))
}

fn parse_opt_finite_f64_arg(obj: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a finite number")),
    }
}

fn parse_referencing_audit(val: &Value) -> Result<ReferencingAudit, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "'referencing' must be a JSON object".to_string())?;
    let reference_compound = obj
        .get("reference_compound")
        .and_then(Value::as_str)
        .ok_or_else(|| "referencing.reference_compound must be a string".to_string())
        .and_then(|s| clean_optional_text_field(s, "referencing.reference_compound"))?;
    let f2_offset_ppm = obj
        .get("f2_offset_ppm")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| "referencing.f2_offset_ppm must be a finite number".to_string())?;
    let f1_offset_ppm = parse_opt_finite_f64_arg(obj, "f1_offset_ppm")?;
    let notes = match obj.get("notes") {
        None | Some(Value::Null) => String::new(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| "referencing.notes must be a string".to_string())
            .and_then(|s| clean_optional_text_field(s, "referencing.notes"))?,
    };
    Ok(ReferencingAudit {
        reference_compound,
        f2_offset_ppm,
        f1_offset_ppm,
        notes,
    })
}

fn parse_multiplet_fit_summary(val: &Value) -> Result<MultipletFitSummary, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "'fit_summary' must be a JSON object".to_string())?;
    let multiplicity = obj
        .get("multiplicity")
        .and_then(Value::as_str)
        .ok_or_else(|| "fit_summary.multiplicity must be a string".to_string())
        .and_then(|s| clean_optional_text_field(s, "fit_summary.multiplicity"))?;
    let couplings_hz = match obj.get("couplings_hz") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| "fit_summary.couplings_hz must be an array".to_string())?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let j = item.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                    "fit_summary.couplings_hz elements must be finite".to_string()
                })?;
                out.push(j);
            }
            out
        }
    };
    let fwhm_hz = parse_opt_finite_f64_arg(obj, "fwhm_hz")?;
    let rms_residual = parse_opt_finite_f64_arg(obj, "rms_residual")?;
    let r_squared = parse_opt_finite_f64_arg(obj, "r_squared")?;
    let integral = parse_opt_finite_f64_arg(obj, "integral")?;
    Ok(MultipletFitSummary {
        multiplicity,
        couplings_hz,
        fwhm_hz,
        rms_residual,
        r_squared,
        integral,
    })
}

fn sync_selection_links_for_observation(
    sel: &mut ActiveRegionSelection,
    obs: &SpectralObservation,
    link_opt: Option<&AssignmentLink>,
) {
    let (f2_lo, f2_hi) = sel.ordered_f2_bounds();
    let f1_win = sel.ordered_f1_bounds();
    let overlaps = observation_overlaps_selection(obs, sel, f2_lo, f2_hi, f1_win);
    let already_linked = sel.linked_observation_ids.contains(&obs.id);
    if !overlaps && !already_linked {
        return;
    }
    if !already_linked {
        sel.linked_observation_ids.push(obs.id.clone());
    }
    for rid in &obs.assigned_resonance_ids {
        if !sel.linked_resonance_ids.contains(rid) {
            sel.linked_resonance_ids.push(rid.clone());
        }
    }
    if let Some(link) = link_opt {
        if !sel.linked_resonance_ids.contains(&link.resonance_id) {
            sel.linked_resonance_ids.push(link.resonance_id.clone());
        }
        if !sel.linked_target_ids.contains(&link.target_id) {
            sel.linked_target_ids.push(link.target_id.clone());
        }
    }
}

/// Execute the `get_active_selection` read-only MCP tool against `snapshot` (`T30.6`).
pub fn execute_get_active_selection(
    snapshot: &McpUiSnapshot,
    args: &Map<String, Value>,
) -> McpCallToolResult {
    let include_unlinked = match args.get("include_unlinked_observations") {
        None | Some(Value::Null) => true,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'include_unlinked_observations' must be a boolean",
                );
            }
        },
    };
    let ppm_margin = match args.get("ppm_margin") {
        None | Some(Value::Null) => 0.0,
        Some(v) => match v.as_f64() {
            Some(m) if m.is_finite() && m >= 0.0 => m,
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'ppm_margin' must be a finite non-negative number",
                );
            }
        },
    };

    let Some(ref sel) = snapshot.active_selection else {
        return McpCallToolResult::ok_json(&json!({
            "has_selection": false,
            "active_selection": Value::Null,
            "prompt_markdown": "No active region selection in the workbench.",
            "evidence_graph_present": snapshot.evidence_graph.is_some(),
            "overlapping_observations": [],
            "overlapping_resonances": [],
            "linked_targets": [],
            "linked_links": [],
            "overlapping_alternative_sets": [],
        }));
    };

    if let Err(msg) = sel.validate() {
        return McpCallToolResult::domain_error("invalid_selection_state", msg);
    }

    let prompt_markdown = format_selection_context_prompt(sel, snapshot.evidence_graph.as_ref());
    if let Some(ref graph) = snapshot.evidence_graph {
        let overlap = query_overlapping_evidence(sel, graph, ppm_margin, include_unlinked);
        McpCallToolResult::ok_json(&json!({
            "has_selection": true,
            "active_selection": sel,
            "prompt_markdown": prompt_markdown,
            "evidence_graph_present": true,
            "overlapping_observations": overlap.observations,
            "overlapping_resonances": overlap.resonances,
            "linked_targets": overlap.targets,
            "linked_links": overlap.links,
            "overlapping_alternative_sets": overlap.alternative_sets,
        }))
    } else {
        McpCallToolResult::ok_json(&json!({
            "has_selection": true,
            "active_selection": sel,
            "prompt_markdown": prompt_markdown,
            "evidence_graph_present": false,
            "overlapping_observations": [],
            "overlapping_resonances": [],
            "linked_targets": [],
            "linked_links": [],
            "overlapping_alternative_sets": [],
        }))
    }
}

/// Execute the `annotate_evidence_region` read-write MCP tool against `snapshot` (`T30.6`).
pub fn execute_annotate_evidence_region(
    policy: &McpSecurityPolicy,
    snapshot: &mut McpUiSnapshot,
    args: &Map<String, Value>,
) -> McpCallToolResult {
    if let Err(sec) = policy.require_write_access("annotate_evidence_region") {
        return sec.to_tool_error_result();
    }

    let Some(raw_obs_id) = args.get("observation_id").and_then(Value::as_str) else {
        return McpCallToolResult::domain_error(
            "invalid_arguments",
            "missing required string argument 'observation_id'",
        );
    };
    let obs_id = match validate_nonempty_clean_id(raw_obs_id, "observation_id") {
        Ok(id) => id,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };

    let overwrite = match args.get("overwrite") {
        None | Some(Value::Null) => false,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'overwrite' must be a boolean",
                );
            }
        },
    };

    let mut graph = snapshot.evidence_graph.clone().unwrap_or_default();
    let existing_obs = graph.observations.iter().find(|o| o.id == obs_id).cloned();
    if existing_obs.is_some() && !overwrite {
        return McpCallToolResult::domain_error(
            "already_exists",
            format!("observation '{obs_id}' already exists; pass overwrite=true to replace it"),
        );
    }

    let experiment = match args.get("experiment") {
        Some(v) if !v.is_null() => {
            let Some(raw) = v.as_str() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'experiment' must be a string",
                );
            };
            match parse_experiment_kind_str(raw) {
                Ok(kind) => kind,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            }
        }
        _ => {
            if let Some(ref existing) = existing_obs {
                existing.experiment.clone()
            } else if let Some(ref sel) = snapshot.active_selection {
                sel.experiment.clone()
            } else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "missing 'experiment' (no active_selection or existing observation to inherit from)",
                );
            }
        }
    };

    let experiment_label = match args.get("experiment_label") {
        Some(v) if !v.is_null() => {
            let Some(raw) = v.as_str() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'experiment_label' must be a string",
                );
            };
            match clean_optional_text_field(raw, "experiment_label") {
                Ok(s) => s,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            }
        }
        _ => existing_obs
            .as_ref()
            .map(|o| o.experiment_label.clone())
            .or_else(|| {
                snapshot
                    .active_selection
                    .as_ref()
                    .map(|s| s.experiment_label.clone())
            })
            .unwrap_or_else(|| experiment_kind_label(&experiment)),
    };

    let ppm_arg = match parse_opt_finite_f64_arg(args, "ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };
    let lo_arg = match parse_opt_finite_f64_arg(args, "lo_ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };
    let hi_arg = match parse_opt_finite_f64_arg(args, "hi_ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };
    let f1_ppm_arg = match parse_opt_finite_f64_arg(args, "f1_ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };
    let f1_lo_arg = match parse_opt_finite_f64_arg(args, "f1_lo_ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };
    let f1_hi_arg = match parse_opt_finite_f64_arg(args, "f1_hi_ppm") {
        Ok(v) => v,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };

    let has_explicit_coords = ppm_arg.is_some()
        || lo_arg.is_some()
        || hi_arg.is_some()
        || f1_ppm_arg.is_some()
        || f1_lo_arg.is_some()
        || f1_hi_arg.is_some();

    let anchor = if !has_explicit_coords {
        if let Some(ref sel) = snapshot.active_selection {
            let (lo, hi) = sel.ordered_f2_bounds();
            if let Some((f1_lo, f1_hi)) = sel.ordered_f1_bounds() {
                SpectralAnchor::CrossPeak2D {
                    f2_ppm: 0.5 * (lo + hi),
                    f1_ppm: 0.5 * (f1_lo + f1_hi),
                    f2_tol_ppm: 0.5 * (hi - lo),
                    f1_tol_ppm: 0.5 * (f1_hi - f1_lo),
                }
            } else {
                SpectralAnchor::Region1D {
                    lo_ppm: lo,
                    hi_ppm: hi,
                }
            }
        } else if let Some(ref existing) = existing_obs {
            existing.anchor
        } else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "annotate_evidence_region requires spectral coordinates ('lo_ppm'/'hi_ppm' or 'ppm') or an active_selection",
            );
        }
    } else {
        let (fallback_lo, fallback_hi) = snapshot
            .active_selection
            .as_ref()
            .map(ActiveRegionSelection::ordered_f2_bounds)
            .unwrap_or((f64::NAN, f64::NAN));
        let (lo_ppm, hi_ppm) = match (lo_arg, hi_arg, ppm_arg) {
            (Some(lo), Some(hi), _) => (lo, hi),
            (Some(lo), None, Some(p)) => (lo, p.max(lo)),
            (None, Some(hi), Some(p)) => (p.min(hi), hi),
            (None, None, Some(p)) => {
                let tol = if is_carbon_1d_experiment(&experiment) {
                    0.25
                } else {
                    0.03
                };
                (p - tol, p + tol)
            }
            (None, None, None) if fallback_lo.is_finite() && fallback_hi.is_finite() => {
                (fallback_lo, fallback_hi)
            }
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "both 'lo_ppm' and 'hi_ppm' (or 'ppm') are required when specifying F2 bounds",
                );
            }
        };
        if lo_ppm > hi_ppm {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("lo_ppm ({lo_ppm}) must be <= hi_ppm ({hi_ppm})"),
            );
        }

        let has_f1 = f1_ppm_arg.is_some()
            || f1_lo_arg.is_some()
            || f1_hi_arg.is_some()
            || (ppm_arg.is_none()
                && lo_arg.is_none()
                && hi_arg.is_none()
                && snapshot
                    .active_selection
                    .as_ref()
                    .is_some_and(ActiveRegionSelection::is_2d));

        if has_f1 {
            let (f1_lo, f1_hi) = match (f1_lo_arg, f1_hi_arg, f1_ppm_arg) {
                (Some(lo), Some(hi), _) => (lo, hi),
                (None, None, Some(p)) => (p - 0.3, p + 0.3),
                (Some(lo), None, Some(p)) => (lo, p.max(lo)),
                (None, Some(hi), Some(p)) => (p.min(hi), hi),
                (None, None, None) => snapshot
                    .active_selection
                    .as_ref()
                    .and_then(ActiveRegionSelection::ordered_f1_bounds)
                    .unwrap_or((f64::NAN, f64::NAN)),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "both 'f1_lo_ppm' and 'f1_hi_ppm' (or 'f1_ppm') are required for 2D anchors",
                    );
                }
            };
            if !f1_lo.is_finite() || !f1_hi.is_finite() || f1_lo > f1_hi {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "2D F1 bounds must be finite with f1_lo_ppm <= f1_hi_ppm",
                );
            }
            let f2_ppm = ppm_arg.unwrap_or(0.5 * (lo_ppm + hi_ppm));
            let f1_ppm = f1_ppm_arg.unwrap_or(0.5 * (f1_lo + f1_hi));
            SpectralAnchor::CrossPeak2D {
                f2_ppm,
                f1_ppm,
                f2_tol_ppm: ((hi_ppm - f2_ppm).abs()).max((f2_ppm - lo_ppm).abs()),
                f1_tol_ppm: ((f1_hi - f1_ppm).abs()).max((f1_ppm - f1_lo).abs()),
            }
        } else if let Some(ppm) = ppm_arg {
            SpectralAnchor::Point1D {
                ppm,
                lo_ppm,
                hi_ppm,
            }
        } else {
            SpectralAnchor::Region1D { lo_ppm, hi_ppm }
        }
    };

    let notes = match args.get("notes").or_else(|| args.get("note")) {
        Some(v) if !v.is_null() => {
            let Some(raw) = v.as_str() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'notes' must be a string",
                );
            };
            match clean_optional_text_field(raw, "notes") {
                Ok(s) => s,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            }
        }
        _ => existing_obs
            .as_ref()
            .map(|o| o.notes.clone())
            .unwrap_or_default(),
    };

    let referencing = match args.get("referencing") {
        Some(v) if !v.is_null() => match parse_referencing_audit(v) {
            Ok(r) => Some(r),
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        },
        Some(Value::Null) => None,
        None => existing_obs.as_ref().and_then(|o| o.referencing.clone()),
        _ => None,
    };

    let fit_summary = match args.get("fit_summary") {
        Some(v) if !v.is_null() => match parse_multiplet_fit_summary(v) {
            Ok(fs) => Some(fs),
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        },
        Some(Value::Null) => None,
        None => existing_obs.as_ref().and_then(|o| o.fit_summary.clone()),
        _ => None,
    };

    let mut assigned_resonance_ids: Vec<String> = match args.get("resonance_ids") {
        Some(v) if !v.is_null() => {
            let Some(arr) = v.as_array() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'resonance_ids' must be an array of strings",
                );
            };
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'resonance_ids' entries must be strings",
                    );
                };
                let clean = match validate_nonempty_clean_id(s, "resonance_ids[]") {
                    Ok(c) => c,
                    Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
                };
                if !ids.contains(&clean) {
                    ids.push(clean);
                }
            }
            ids
        }
        _ => existing_obs
            .as_ref()
            .map(|o| o.assigned_resonance_ids.clone())
            .unwrap_or_default(),
    };

    let mut created_or_updated_res: Option<ResonanceEntity> = None;
    if let Some(res_val) = args.get("resonance").filter(|v| !v.is_null()) {
        let Some(res_obj) = res_val.as_object() else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "'resonance' must be a JSON object",
            );
        };
        let Some(raw_rid) = res_obj.get("id").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "resonance.id must be a string",
            );
        };
        let rid = match validate_nonempty_clean_id(raw_rid, "resonance.id") {
            Ok(id) => id,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let Some(raw_nuc) = res_obj.get("nucleus").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "resonance.nucleus must be a string",
            );
        };
        let nucleus = match parse_evidence_nucleus_str(raw_nuc) {
            Ok(n) => n,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let Some(shift_ppm) = res_obj
            .get("shift_ppm")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
        else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "resonance.shift_ppm must be a finite number",
            );
        };
        let sd_ppm = match parse_opt_finite_f64_arg(res_obj, "sd_ppm") {
            Ok(v) => v,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let existing_res = graph.resonances.iter().find(|r| r.id == rid).cloned();
        if existing_res.is_some() && !overwrite {
            return McpCallToolResult::domain_error(
                "already_exists",
                format!("resonance '{rid}' already exists; pass overwrite=true to replace it"),
            );
        }
        let label = match res_obj.get("label") {
            Some(v) if !v.is_null() => {
                let Some(s) = v.as_str() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "resonance.label must be a string",
                    );
                };
                match clean_optional_text_field(s, "resonance.label") {
                    Ok(c) => c,
                    Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
                }
            }
            _ => existing_res
                .as_ref()
                .map(|r| r.label.clone())
                .unwrap_or_else(|| {
                    format!(
                        "{} @ {:.3} ppm",
                        evidence_nucleus_label(&nucleus),
                        shift_ppm
                    )
                }),
        };

        let mut observation_ids = existing_res
            .as_ref()
            .map(|r| r.observation_ids.clone())
            .unwrap_or_default();
        if !observation_ids.contains(&obs_id) {
            observation_ids.push(obs_id.clone());
        }
        let entity = ResonanceEntity {
            id: rid.clone(),
            label,
            nucleus,
            shift_ppm,
            sd_ppm,
            observation_ids,
        };
        if let Some(pos) = graph.resonances.iter().position(|r| r.id == rid) {
            graph.resonances[pos] = entity.clone();
        } else {
            graph.resonances.push(entity.clone());
        }
        if !assigned_resonance_ids.contains(&rid) {
            assigned_resonance_ids.push(rid);
        }
        created_or_updated_res = Some(entity);
    }

    for rid in &assigned_resonance_ids {
        if let Some(res) = graph.resonances.iter_mut().find(|r| &r.id == rid) {
            if !res.observation_ids.contains(&obs_id) {
                res.observation_ids.push(obs_id.clone());
            }
        }
    }

    let obs = SpectralObservation {
        id: obs_id.clone(),
        experiment,
        experiment_label,
        anchor,
        referencing,
        fit_summary,
        assigned_resonance_ids,
        notes,
    };

    let updated_existing = if let Some(pos) = graph.observations.iter().position(|o| o.id == obs_id)
    {
        graph.observations[pos] = obs.clone();
        true
    } else {
        graph.observations.push(obs.clone());
        false
    };

    let mut created_or_updated_link: Option<AssignmentLink> = None;
    if let Some(link_val) = args.get("assignment_link").filter(|v| !v.is_null()) {
        let Some(link_obj) = link_val.as_object() else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "'assignment_link' must be a JSON object",
            );
        };
        let Some(raw_lid) = link_obj.get("id").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "assignment_link.id must be a string",
            );
        };
        let link_id = match validate_nonempty_clean_id(raw_lid, "assignment_link.id") {
            Ok(id) => id,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let resonance_id = match link_obj.get("resonance_id").and_then(Value::as_str) {
            Some(raw) => match validate_nonempty_clean_id(raw, "assignment_link.resonance_id") {
                Ok(id) => id,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            },
            None => {
                if let Some(ref res) = created_or_updated_res {
                    res.id.clone()
                } else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "assignment_link.resonance_id is required when 'resonance' is omitted",
                    );
                }
            }
        };
        let Some(raw_tid) = link_obj.get("target_id").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "assignment_link.target_id must be a string",
            );
        };
        let target_id = match validate_nonempty_clean_id(raw_tid, "assignment_link.target_id") {
            Ok(id) => id,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let Some(raw_mode) = link_obj.get("mode").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "assignment_link.mode must be a string",
            );
        };
        let mode = match parse_assignment_mode_str(raw_mode) {
            Ok(m) => m,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        let Some(confidence) = link_obj
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
        else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "assignment_link.confidence must be a finite number in [0, 1]",
            );
        };
        let locked = match link_obj.get("locked") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "assignment_link.locked must be a boolean",
                    );
                }
            },
        };
        let rationale = match link_obj.get("rationale") {
            None | Some(Value::Null) => String::new(),
            Some(v) => match v.as_str() {
                Some(s) => match clean_optional_text_field(s, "assignment_link.rationale") {
                    Ok(c) => c,
                    Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
                },
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "assignment_link.rationale must be a string",
                    );
                }
            },
        };
        let link = AssignmentLink {
            id: link_id.clone(),
            resonance_id,
            target_id,
            mode,
            confidence,
            locked,
            rationale,
        };
        if let Some(pos) = graph.links.iter().position(|l| l.id == link_id) {
            if !overwrite {
                return McpCallToolResult::domain_error(
                    "already_exists",
                    format!("assignment_link '{link_id}' already exists; pass overwrite=true to replace it"),
                );
            }
            graph.links[pos] = link.clone();
        } else {
            graph.links.push(link.clone());
        }
        created_or_updated_link = Some(link);
    }

    if let Err(errs) = graph.validate() {
        return evidence_graph_error_to_tool_result(&errs[0]);
    }

    let counts = json!({
        "observations": graph.observations.len(),
        "resonances": graph.resonances.len(),
        "targets": graph.targets.len(),
        "links": graph.links.len(),
        "alternative_sets": graph.alternative_sets.len(),
    });
    snapshot.evidence_graph = Some(graph);
    if let Some(ref mut sel) = snapshot.active_selection {
        sync_selection_links_for_observation(sel, &obs, created_or_updated_link.as_ref());
    }

    McpCallToolResult::ok_json(&json!({
        "status": if updated_existing { "updated" } else { "added" },
        "observation": obs,
        "resonance": created_or_updated_res,
        "assignment_link": created_or_updated_link,
        "graph_counts": counts,
    }))
}

/// Execute the `propose_assignment_alternatives` read-write MCP tool against `snapshot` (`T30.6`).
pub fn execute_propose_assignment_alternatives(
    policy: &McpSecurityPolicy,
    snapshot: &mut McpUiSnapshot,
    args: &Map<String, Value>,
) -> McpCallToolResult {
    if let Err(sec) = policy.require_write_access("propose_assignment_alternatives") {
        return sec.to_tool_error_result();
    }

    let Some(raw_id) = args
        .get("id")
        .or_else(|| args.get("alternative_set_id"))
        .and_then(Value::as_str)
    else {
        return McpCallToolResult::domain_error(
            "invalid_arguments",
            "missing required string argument 'id'",
        );
    };
    let alt_id = match validate_nonempty_clean_id(raw_id, "id") {
        Ok(id) => id,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };

    let Some(raw_label) = args.get("label").and_then(Value::as_str) else {
        return McpCallToolResult::domain_error(
            "invalid_arguments",
            "missing required string argument 'label'",
        );
    };
    let label = match validate_nonempty_clean_id(raw_label, "label") {
        Ok(l) => l,
        Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
    };

    let Some(raw_cands) = args.get("candidates").and_then(Value::as_array) else {
        return McpCallToolResult::domain_error(
            "invalid_arguments",
            "missing required array argument 'candidates'",
        );
    };

    let mut candidates = Vec::with_capacity(raw_cands.len());
    let mut prob_sum = 0.0f64;
    for (idx, item) in raw_cands.iter().enumerate() {
        let Some(cobj) = item.as_object() else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("candidates[{idx}] must be a JSON object"),
            );
        };
        let Some(raw_cid) = cobj.get("candidate_id").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("candidates[{idx}].candidate_id must be a string"),
            );
        };
        let candidate_id =
            match validate_nonempty_clean_id(raw_cid, &format!("candidates[{idx}].candidate_id")) {
                Ok(id) => id,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            };
        let Some(raw_pairings) = cobj.get("pairings").and_then(Value::as_array) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("candidates[{idx}].pairings must be an array"),
            );
        };
        let mut pairings = Vec::with_capacity(raw_pairings.len());
        for (pidx, pval) in raw_pairings.iter().enumerate() {
            let Some(pobj) = pval.as_object() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("candidates[{idx}].pairings[{pidx}] must be an object"),
                );
            };
            let Some(raw_rid) = pobj.get("resonance_id").and_then(Value::as_str) else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("candidates[{idx}].pairings[{pidx}].resonance_id must be a string"),
                );
            };
            let resonance_id = match validate_nonempty_clean_id(raw_rid, "resonance_id") {
                Ok(id) => id,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            };
            let Some(raw_tid) = pobj.get("target_id").and_then(Value::as_str) else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("candidates[{idx}].pairings[{pidx}].target_id must be a string"),
                );
            };
            let target_id = match validate_nonempty_clean_id(raw_tid, "target_id") {
                Ok(id) => id,
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            };
            pairings.push(AlternativePairing {
                resonance_id,
                target_id,
            });
        }
        let posterior_prob = match parse_opt_finite_f64_arg(cobj, "posterior_prob") {
            Ok(p) => p,
            Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
        };
        if let Some(p) = posterior_prob {
            prob_sum += p;
        }
        let note = match cobj.get("note") {
            None | Some(Value::Null) => String::new(),
            Some(v) => match v.as_str() {
                Some(s) => match clean_optional_text_field(s, "candidate.note") {
                    Ok(c) => c,
                    Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
                },
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("candidates[{idx}].note must be a string"),
                    );
                }
            },
        };
        candidates.push(AssignmentAlternativeCandidate {
            candidate_id,
            pairings,
            posterior_prob,
            note,
        });
    }

    if prob_sum > 1.0 + 1e-6 {
        return McpCallToolResult::domain_error(
            "invalid_posterior_sum",
            format!("candidate posterior_prob sum ({prob_sum:.4}) must not exceed 1.0"),
        );
    }

    let alt_set = AssignmentAlternativeSet {
        id: alt_id.clone(),
        label,
        candidates,
    };

    let overwrite = match args.get("overwrite") {
        None | Some(Value::Null) => false,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'overwrite' must be a boolean",
                );
            }
        },
    };

    let mut graph = snapshot.evidence_graph.clone().unwrap_or_default();
    let existing_pos = graph.alternative_sets.iter().position(|a| a.id == alt_id);
    let updated_existing = if let Some(pos) = existing_pos {
        if !overwrite {
            let msg = format!(
                "alternative_set '{alt_id}' already exists; pass overwrite=true to replace it"
            );
            return McpCallToolResult::domain_error("already_exists", msg);
        }
        graph.alternative_sets[pos] = alt_set.clone();
        true
    } else {
        graph.alternative_sets.push(alt_set.clone());
        false
    };

    if let Err(errs) = graph.validate() {
        return evidence_graph_error_to_tool_result(&errs[0]);
    }

    let counts = json!({
        "observations": graph.observations.len(),
        "resonances": graph.resonances.len(),
        "targets": graph.targets.len(),
        "links": graph.links.len(),
        "alternative_sets": graph.alternative_sets.len(),
    });
    snapshot.evidence_graph = Some(graph);
    if let Some(ref mut sel) = snapshot.active_selection {
        let touches_selection = alt_set.candidates.iter().any(|c| {
            c.pairings.iter().any(|p| {
                sel.linked_resonance_ids.contains(&p.resonance_id)
                    || sel.linked_target_ids.contains(&p.target_id)
            })
        });
        if touches_selection && !sel.linked_alternative_set_ids.contains(&alt_set.id) {
            sel.linked_alternative_set_ids.push(alt_set.id.clone());
        }
    }

    McpCallToolResult::ok_json(&json!({
        "status": if updated_existing { "updated" } else { "added" },
        "alternative_set": alt_set,
        "graph_counts": counts,
    }))
}

/// MCP tool descriptors for the Phase 30 interactive region-lasso and `EvidenceGraph` loop
/// (`get_active_selection`, `annotate_evidence_region`, `propose_assignment_alternatives`).
pub fn region_lasso_tool_descriptors() -> Vec<McpToolDescriptor> {
    vec![
        McpToolDescriptor {
            name: "get_active_selection".to_string(),
            description: "Inspect the active 1D/2D lasso region selection, prompt-ready Markdown summary, signed-J fitted multiplets, and overlapping EvidenceGraph entries (ReadOnly-safe).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "include_unlinked_observations": {
                        "type": "boolean",
                        "description": "Include overlapping SpectralObservation entries not yet linked to a MolecularTarget (default: true)."
                    },
                    "ppm_margin": {
                        "type": "number",
                        "description": "Optional non-negative chemical-shift overlap margin in ppm around the active window (default: 0.0)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Get Active Region Lasso Selection & Evidence".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "annotate_evidence_region".to_string(),
            description: "Validate and add or update a SpectralObservation (plus optional ResonanceEntity, notes, MultipletFitSummary, and AssignmentLink) in EvidenceGraph (requires ReadWrite access mode).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "observation_id": {
                        "type": "string",
                        "description": "Unique SpectralObservation identifier to create or update."
                    },
                    "experiment": {
                        "type": "string",
                        "description": "Experiment kind ('1H', '13C', 'HSQC', 'HMBC', 'COSY', 'NOESY', 'TOCSY', 'DEPT135', or custom). Defaults to active_selection experiment."
                    },
                    "experiment_label": {
                        "type": "string",
                        "description": "Human-readable experiment label. Defaults to active_selection experiment_label."
                    },
                    "ppm": {
                        "type": "number",
                        "description": "Optional 1D peak center in ppm (creates Point1D anchor)."
                    },
                    "lo_ppm": {
                        "type": "number",
                        "description": "Lower F2 window bound in ppm (defaults to active_selection lo_ppm)."
                    },
                    "hi_ppm": {
                        "type": "number",
                        "description": "Upper F2 window bound in ppm (defaults to active_selection hi_ppm)."
                    },
                    "f1_ppm": {
                        "type": "number",
                        "description": "Optional 2D F1 peak center in ppm (creates CrossPeak2D anchor)."
                    },
                    "f1_lo_ppm": {
                        "type": "number",
                        "description": "Optional 2D F1 lower bound in ppm."
                    },
                    "f1_hi_ppm": {
                        "type": "number",
                        "description": "Optional 2D F1 upper bound in ppm."
                    },
                    "notes": {
                        "type": "string",
                        "description": "Spectroscopic annotation notes attached to the observation."
                    },
                    "referencing": {
                        "type": "object",
                        "properties": {
                            "reference_compound": { "type": "string" },
                            "f2_offset_ppm": { "type": "number" },
                            "f1_offset_ppm": { "type": ["number", "null"] },
                            "notes": { "type": "string" }
                        },
                        "required": ["reference_compound", "f2_offset_ppm"],
                        "additionalProperties": false
                    },
                    "fit_summary": {
                        "type": "object",
                        "properties": {
                            "multiplicity": { "type": "string" },
                            "couplings_hz": { "type": "array", "items": { "type": "number" } },
                            "fwhm_hz": { "type": ["number", "null"] },
                            "rms_residual": { "type": ["number", "null"] },
                            "r_squared": { "type": ["number", "null"] },
                            "integral": { "type": ["number", "null"] }
                        },
                        "required": ["multiplicity"],
                        "additionalProperties": false
                    },
                    "resonance_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Existing ResonanceEntity IDs to attach to this observation."
                    },
                    "resonance": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "label": { "type": "string" },
                            "nucleus": { "type": "string" },
                            "shift_ppm": { "type": "number" },
                            "sd_ppm": { "type": ["number", "null"] }
                        },
                        "required": ["id", "nucleus", "shift_ppm"],
                        "additionalProperties": false
                    },
                    "assignment_link": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "resonance_id": { "type": "string" },
                            "target_id": { "type": "string" },
                            "mode": { "type": "string", "enum": ["exact", "collective", "ambiguous"] },
                            "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                            "locked": { "type": "boolean" },
                            "rationale": { "type": "string" }
                        },
                        "required": ["id", "target_id", "mode", "confidence"],
                        "additionalProperties": false
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Explicitly allow replacing an existing observation, resonance, or assignment_link with the same ID (default: false; create-only)."
                    }
                },
                "required": ["observation_id"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Annotate EvidenceGraph Region Observation".to_string(),
                read_only_hint: false,
                // Create-only by default (`overwrite: false` fails closed on duplicate IDs) and
                // mutates only in-memory EvidenceGraph state rather than overwriting files on disk.
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "propose_assignment_alternatives".to_string(),
            description: "Validate and register or update a mutually exclusive AssignmentAlternativeSet swap set in EvidenceGraph, failing closed on dangling IDs or Exact-vs-alternative conflicts (requires ReadWrite access mode).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Unique AssignmentAlternativeSet identifier."
                    },
                    "label": {
                        "type": "string",
                        "description": "Human-readable description of the swap set."
                    },
                    "candidates": {
                        "type": "array",
                        "minItems": 2,
                        "items": {
                            "type": "object",
                            "properties": {
                                "candidate_id": { "type": "string" },
                                "pairings": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "resonance_id": { "type": "string" },
                                            "target_id": { "type": "string" }
                                        },
                                        "required": ["resonance_id", "target_id"],
                                        "additionalProperties": false
                                    }
                                },
                                "posterior_prob": { "type": ["number", "null"], "minimum": 0.0, "maximum": 1.0 },
                                "note": { "type": "string" }
                            },
                            "required": ["candidate_id", "pairings"],
                            "additionalProperties": false
                        }
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Explicitly allow replacing an existing AssignmentAlternativeSet with the same ID (default: false; create-only)."
                    }
                },
                "required": ["id", "label", "candidates"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Propose Ambiguous Swap-Set Assignment Alternatives".to_string(),
                read_only_hint: false,
                // Create-only by default (`overwrite: false` fails closed on duplicate IDs) and
                // mutates only in-memory EvidenceGraph state rather than overwriting files on disk.
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
    ]
}

/// Clean-room Model Context Protocol JSON-RPC 2.0 server instance.
#[derive(Clone, Debug)]
pub struct McpServer {
    policy: McpSecurityPolicy,
    initialized: bool,
    negotiated_protocol_version: String,
    client_name: Option<String>,
    test_panic_probe_enabled: bool,
    /// Untrusted strings harvested from workspace inputs during the current `tools/call`.
    untrusted_taint: RefCell<UntrustedTaintSet>,
    /// Live UI region-lasso selection and cross-spectrum evidence graph state (`T30.6`).
    ui_snapshot: McpUiSnapshot,
}

impl McpServer {
    pub fn new(policy: McpSecurityPolicy) -> Self {
        Self {
            policy,
            initialized: false,
            negotiated_protocol_version: MCP_PROTOCOL_VERSION.to_string(),
            client_name: None,
            test_panic_probe_enabled: false,
            untrusted_taint: RefCell::new(UntrustedTaintSet::default()),
            ui_snapshot: McpUiSnapshot::default(),
        }
    }

    /// Borrow the live [`McpUiSnapshot`] attached to this server.
    pub fn ui_snapshot(&self) -> &McpUiSnapshot {
        &self.ui_snapshot
    }

    /// Mutably borrow the live [`McpUiSnapshot`] attached to this server.
    pub fn ui_snapshot_mut(&mut self) -> &mut McpUiSnapshot {
        &mut self.ui_snapshot
    }

    /// Replace the live [`McpUiSnapshot`] attached to this server.
    pub fn set_ui_snapshot(&mut self, snapshot: McpUiSnapshot) {
        self.ui_snapshot = snapshot;
    }

    /// Update the active 1D/2D region selection on this server.
    pub fn set_active_selection(&mut self, selection: Option<ActiveRegionSelection>) {
        self.ui_snapshot.active_selection = selection;
    }

    /// Borrow the active 1D/2D region selection on this server.
    pub fn active_selection(&self) -> Option<&ActiveRegionSelection> {
        self.ui_snapshot.active_selection.as_ref()
    }

    /// Update the [`EvidenceGraph`] attached to this server.
    pub fn set_evidence_graph(&mut self, graph: Option<EvidenceGraph>) {
        self.ui_snapshot.evidence_graph = graph;
    }

    /// Borrow the [`EvidenceGraph`] attached to this server.
    pub fn evidence_graph(&self) -> Option<&EvidenceGraph> {
        self.ui_snapshot.evidence_graph.as_ref()
    }

    /// Register one untrusted, file-derived string for success-path output scrubbing.
    fn taint(&self, raw: &str) {
        self.untrusted_taint.borrow_mut().add(raw);
    }

    /// Register every non-conforming component of an untrusted (workspace file/directory) path.
    fn taint_path(&self, raw: &str) {
        self.untrusted_taint.borrow_mut().add_path_components(raw);
    }

    /// Register every string leaf / map key of a parsed (attacker-controllable) input structure,
    /// skipping parser-generated prose fields ([`TAINT_HARVEST_SKIP_KEYS`]).
    fn taint_serialized<T: Serialize>(&self, parsed: &T) {
        if let Ok(v) = serde_json::to_value(parsed) {
            self.untrusted_taint.borrow_mut().harvest_value(&v);
        }
    }

    /// Register residue names and shift atom names of a parsed NMR-STAR / NEF reference.
    fn taint_reference(&self, r: &Reference) {
        let mut t = self.untrusted_taint.borrow_mut();
        for rn in &r.sequence {
            t.add(rn);
        }
        for (_, atom) in r.shifts.keys().chain(r.ambiguity_codes.keys()) {
            t.add(atom);
        }
    }

    /// Test-only hook enabling `__test_panic_probe` in `tools/call` to verify `catch_unwind`
    /// isolation across `stdio` and HTTP transports without exposing a public tool descriptor.
    #[doc(hidden)]
    pub fn enable_test_panic_probe(&mut self) {
        self.test_panic_probe_enabled = true;
    }

    pub fn policy(&self) -> &McpSecurityPolicy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut McpSecurityPolicy {
        &mut self.policy
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    pub fn negotiated_protocol_version(&self) -> &str {
        &self.negotiated_protocol_version
    }

    /// Dispatch a single raw JSON-RPC 2.0 string (single request, notification, or batch).
    /// Returns `None` for notifications (no `"id"` field) per JSON-RPC 2.0.
    pub fn handle_json_request(&mut self, raw_json: &str) -> Option<String> {
        if raw_json.len() > MAX_MCP_FRAME_BYTES {
            let resp = JsonRpcResponse::error(
                Value::Null,
                ERR_INVALID_REQUEST,
                format!("JSON-RPC frame exceeds maximum size ({MAX_MCP_FRAME_BYTES} bytes)"),
                None,
            );
            return serde_json::to_string(&resp).ok();
        }

        let parsed: Value = match serde_json::from_str(raw_json) {
            Ok(v) => v,
            Err(e) => {
                let resp = JsonRpcResponse::error(
                    Value::Null,
                    ERR_PARSE_ERROR,
                    format!("malformed JSON: {e}"),
                    None,
                );
                return serde_json::to_string(&resp).ok();
            }
        };

        match parsed {
            Value::Object(obj) => self
                .dispatch_request_object(obj)
                .and_then(|resp| serde_json::to_string(&resp).ok()),
            Value::Array(items) => {
                if items.is_empty() {
                    let resp = JsonRpcResponse::error(
                        Value::Null,
                        ERR_INVALID_REQUEST,
                        "JSON-RPC batch array must not be empty",
                        None,
                    );
                    return serde_json::to_string(&resp).ok();
                }
                let mut responses = Vec::new();
                for item in items {
                    match item {
                        Value::Object(obj) => {
                            if let Some(r) = self.dispatch_request_object(obj) {
                                responses.push(r);
                            }
                        }
                        _ => responses.push(JsonRpcResponse::error(
                            Value::Null,
                            ERR_INVALID_REQUEST,
                            "batch item must be a JSON-RPC request object",
                            None,
                        )),
                    }
                }
                if responses.is_empty() {
                    None
                } else {
                    serde_json::to_string(&responses).ok()
                }
            }
            _ => {
                let resp = JsonRpcResponse::error(
                    Value::Null,
                    ERR_INVALID_REQUEST,
                    "JSON-RPC payload must be a JSON object or non-empty batch array",
                    None,
                );
                serde_json::to_string(&resp).ok()
            }
        }
    }

    fn dispatch_request_object(&mut self, mut obj: Map<String, Value>) -> Option<JsonRpcResponse> {
        let has_id = obj.contains_key("id");
        let raw_id = obj.remove("id").unwrap_or(Value::Null);
        if has_id && !matches!(raw_id, Value::Null | Value::Number(_) | Value::String(_)) {
            return Some(JsonRpcResponse::error(
                Value::Null,
                ERR_INVALID_REQUEST,
                "JSON-RPC 'id' must be a string, number, or null",
                None,
            ));
        }

        let Some(ver) = obj.get("jsonrpc").and_then(Value::as_str) else {
            return Some(JsonRpcResponse::error(
                if has_id { raw_id } else { Value::Null },
                ERR_INVALID_REQUEST,
                "missing or non-string 'jsonrpc' field (expected '2.0')",
                None,
            ));
        };
        if ver != JSONRPC_VERSION {
            return Some(JsonRpcResponse::error(
                if has_id { raw_id } else { Value::Null },
                ERR_INVALID_REQUEST,
                format!("unsupported jsonrpc version '{ver}' (expected '2.0')"),
                None,
            ));
        }

        let Some(method) = obj
            .get("method")
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            return Some(JsonRpcResponse::error(
                if has_id { raw_id } else { Value::Null },
                ERR_INVALID_REQUEST,
                "missing or non-string 'method' field",
                None,
            ));
        };

        let params = obj.remove("params");
        if let Some(ref p) = params {
            if !matches!(p, Value::Object(_) | Value::Array(_) | Value::Null) {
                return Some(JsonRpcResponse::error(
                    if has_id { raw_id } else { Value::Null },
                    ERR_INVALID_REQUEST,
                    "JSON-RPC 'params' must be a structured object or array when present",
                    None,
                ));
            }
        }

        // Notifications (no `id` member) never produce a JSON-RPC response.
        if !has_id {
            match method.as_str() {
                "notifications/initialized" | "initialized" => {
                    self.initialized = true;
                }
                "notifications/cancelled" => {}
                _ => {}
            }
            return None;
        }

        let outcome = match method.as_str() {
            "initialize" => self.rpc_initialize(params),
            "ping" => Ok(json!({})),
            "tools/list" => self.rpc_tools_list(),
            "tools/call" => self.rpc_tools_call(params),
            "resources/list" => self.rpc_resources_list(),
            "resources/templates/list" => Ok(json!({
                "resourceTemplates": [
                    {
                        "uriTemplate": "nmr://file/{root_index}/{relative_path}",
                        "name": "Sandboxed Workspace NMR File",
                        "description": "Read a sandboxed NMR-STAR (.str), NEF (.nef), peak TSV (.tsv), or FASTA (.fasta) file inside allowed_roots.",
                        "mimeType": "text/plain"
                    }
                ]
            })),
            "resources/read" => self.rpc_resources_read(params),
            "prompts/list" => self.rpc_prompts_list(),
            "prompts/get" => self.rpc_prompts_get(params),
            _ => Err(JsonRpcError {
                code: ERR_METHOD_NOT_FOUND,
                message: format!("method not found: '{method}'"),
                data: None,
            }),
        };

        Some(match outcome {
            Ok(val) => JsonRpcResponse::success(raw_id, val),
            Err(err) => JsonRpcResponse::from_rpc_error(raw_id, err),
        })
    }

    fn rpc_initialize(&mut self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let obj = require_params_object_or_empty(params, "initialize")?;
        if let Some(req_ver) = obj.get("protocolVersion").and_then(Value::as_str) {
            if SUPPORTED_MCP_PROTOCOL_VERSIONS.contains(&req_ver) {
                self.negotiated_protocol_version = req_ver.to_string();
            } else {
                self.negotiated_protocol_version = MCP_PROTOCOL_VERSION.to_string();
            }
        }
        if let Some(cname) = obj
            .get("clientInfo")
            .and_then(Value::as_object)
            .and_then(|ci| ci.get("name"))
            .and_then(Value::as_str)
        {
            self.client_name = Some(cname.to_string());
        }
        self.initialized = true;

        Ok(json!({
            "protocolVersion": self.negotiated_protocol_version,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "subscribe": false, "listChanged": false },
                "prompts": { "listChanged": false }
            },
            "serverInfo": {
                "name": "ferric-mcp",
                "version": crate::VERSION
            },
            "instructions": format!(
                "Clean-room biomolecular & analytical NMR MCP server (mode: {}). All file paths are strictly confined to canonicalized workspace roots; backbone solvers remain sequence-only and torsion predictions enforce the <=25% HomologFirewall.",
                self.policy.access_mode().as_str()
            )
        }))
    }

    fn rpc_tools_list(&self) -> Result<Value, JsonRpcError> {
        let mut tools = builtin_tool_descriptors();
        if self.policy.access_mode() == McpAccessMode::ReadOnly
            && self.policy.hide_write_tools_in_read_only()
        {
            tools.retain(|t| t.annotations.read_only_hint);
        }
        serde_json::to_value(json!({ "tools": tools })).map_err(|e| JsonRpcError {
            code: ERR_INTERNAL_ERROR,
            message: format!("failed to serialize tool list: {e}"),
            data: None,
        })
    }

    fn rpc_tools_call(&mut self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let obj = require_params_object(params, "tools/call")?;
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return Err(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: "tools/call requires string parameter 'name'".to_string(),
                data: None,
            });
        };

        let args_map: Map<String, Value> = match obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => {
                return Err(JsonRpcError {
                    code: ERR_INVALID_PARAMS,
                    message: "tools/call 'arguments' must be a JSON object".to_string(),
                    data: None,
                });
            }
        };

        if !(self.test_panic_probe_enabled && name == "__test_panic_probe")
            && !matches!(
                name,
                "inspect_nmr_directory"
                    | "read_nmrstar_summary"
                    | "read_peak_list_summary"
                    | "evaluate_dataset_qc"
                    | "predict_homolog_free_torsions"
                    | "fit_relaxation_or_exchange"
                    | "track_csp_titration"
                    | "analyze_nmr1d_spectrum"
                    | "fit_dosy_diffusion"
                    | "run_metabolomics_chemometrics"
                    | "reaction_detect_drift"
                    | "reaction_fit_kinetics"
                    | "reaction_mcr_als"
                    | "zz_exchange_fit"
                    | "zz_exchange_global"
                    | "af_concordance"
                    | "predict_structure_shifts"
                    | "score_cofold_poses"
                    | "classify_excited_state"
                    | "write_curated_peak_tsv"
                    | "export_nmrstar_shifts"
                    | "get_active_selection"
                    | "annotate_evidence_region"
                    | "propose_assignment_alternatives"
                    | "project_inspect"
                    | "project_list_starters"
                    | "project_diff"
                    | "project_export_share_link"
                    | "project_create"
                    | "project_sanitize"
                    | "protein_plan_starting_point"
                    | "ensemble_bme_reweight"
                    | "predict_protein_coil_shifts"
                    | "elucidate_structure_loop"
                    | "predict_heteronucleus_shifts"
                    | "conformer_dp4_score"
                    | "generate_3d_conformers"
                    | "generate_structures"
            )
        {
            return Err(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: format!("unknown MCP tool '{name}'"),
                data: None,
            });
        }

        self.untrusted_taint.replace(UntrustedTaintSet::default());
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match name {
            "inspect_nmr_directory" => self.tool_inspect_nmr_directory(&args_map),
            "read_nmrstar_summary" => self.tool_read_nmrstar_summary(&args_map),
            "read_peak_list_summary" => self.tool_read_peak_list_summary(&args_map),
            "evaluate_dataset_qc" => self.tool_evaluate_dataset_qc(&args_map),
            "predict_homolog_free_torsions" => self.tool_predict_homolog_free_torsions(&args_map),
            "fit_relaxation_or_exchange" => self.tool_fit_relaxation_or_exchange(&args_map),
            "track_csp_titration" => self.tool_track_csp_titration(&args_map),
            "analyze_nmr1d_spectrum" => self.tool_analyze_nmr1d_spectrum(&args_map),
            "fit_dosy_diffusion" => self.tool_fit_dosy_diffusion(&args_map),
            "run_metabolomics_chemometrics" => self.tool_run_metabolomics_chemometrics(&args_map),
            "reaction_detect_drift" => self.tool_reaction_detect_drift(&args_map),
            "reaction_fit_kinetics" => self.tool_reaction_fit_kinetics(&args_map),
            "reaction_mcr_als" => self.tool_reaction_mcr_als(&args_map),
            "zz_exchange_fit" => self.tool_zz_exchange_fit(&args_map),
            "zz_exchange_global" => self.tool_zz_exchange_global(&args_map),
            "af_concordance" => self.tool_af_concordance(&args_map),
            "predict_structure_shifts" => self.tool_predict_structure_shifts(&args_map),
            "score_cofold_poses" => self.tool_score_cofold_poses(&args_map),
            "classify_excited_state" => self.tool_classify_excited_state(&args_map),
            "write_curated_peak_tsv" => self.tool_write_curated_peak_tsv(&args_map),
            "export_nmrstar_shifts" => self.tool_export_nmrstar_shifts(&args_map),
            "get_active_selection" => execute_get_active_selection(&self.ui_snapshot, &args_map),
            "annotate_evidence_region" => {
                execute_annotate_evidence_region(&self.policy, &mut self.ui_snapshot, &args_map)
            }
            "propose_assignment_alternatives" => execute_propose_assignment_alternatives(
                &self.policy,
                &mut self.ui_snapshot,
                &args_map,
            ),
            "project_inspect" => self.tool_project_inspect(&args_map),
            "project_list_starters" => self.tool_project_list_starters(&args_map),
            "project_diff" => self.tool_project_diff(&args_map),
            "project_export_share_link" => self.tool_project_export_share_link(&args_map),
            "project_create" => self.tool_project_create(&args_map),
            "project_sanitize" => self.tool_project_sanitize(&args_map),
            "protein_plan_starting_point" => self.tool_protein_plan_starting_point(&args_map),
            "ensemble_bme_reweight" => self.tool_ensemble_bme_reweight(&args_map),
            "predict_protein_coil_shifts" => self.tool_predict_protein_coil_shifts(&args_map),
            "elucidate_structure_loop" => self.tool_elucidate_structure_loop(&args_map),
            "predict_heteronucleus_shifts" => self.tool_predict_heteronucleus_shifts(&args_map),
            "conformer_dp4_score" => self.tool_conformer_dp4_score(&args_map),
            "generate_3d_conformers" => self.tool_generate_3d_conformers(&args_map),
            "generate_structures" => self.tool_generate_structures(&args_map),
            "__test_panic_probe" => {
                panic!("simulated internal tool panic for MCP catch_unwind guard verification");
            }
            _ => McpCallToolResult::domain_error("invalid_arguments", "unknown MCP tool"),
        }));

        let mut result = match caught {
            Ok(res) => res,
            Err(_) => McpCallToolResult::domain_error(
                "internal_tool_panic",
                format!("internal panic caught while executing MCP tool '{name}'; server state preserved"),
            ),
        };
        // `21F:B9`: success paths never echo attacker-controlled workspace strings verbatim.
        let taint = self.untrusted_taint.replace(UntrustedTaintSet::default());
        if result.is_error != Some(true) {
            scrub_untrusted_tool_output(&mut result, &taint);
        }

        serde_json::to_value(result).map_err(|e| JsonRpcError {
            code: ERR_INTERNAL_ERROR,
            message: format!("failed to serialize tool result: {e}"),
            data: None,
        })
    }

    fn rpc_resources_list(&self) -> Result<Value, JsonRpcError> {
        let mut resources = vec![
            McpResourceDescriptor {
                uri: "nmr://workspace/policy".to_string(),
                name: "Workspace Security Policy".to_string(),
                description: "Active MCP access mode (read-only vs read-write) and canonicalized sandbox root count.".to_string(),
                mime_type: "application/json".to_string(),
            },
            McpResourceDescriptor {
                uri: "nmr://catalog/experiments".to_string(),
                name: "Supported NMR Experiments & Regimes".to_string(),
                description: "Canonical multidimensional NMR correlation rules and clean-room solver regimes.".to_string(),
                mime_type: "application/json".to_string(),
            },
        ];

        if !self.policy.allowed_roots().is_empty() {
            resources.push(McpResourceDescriptor {
                uri: "nmr://workspace/inventory".to_string(),
                name: "Primary Workspace NMR Inventory".to_string(),
                description:
                    "Auto-classified spectrometer folders, pulse sequences, FASTA, and STAR/NEF files."
                        .to_string(),
                mime_type: "application/json".to_string(),
            });

            for (root_idx, root) in self.policy.allowed_roots().iter().enumerate() {
                let mut discovered = Vec::new();
                collect_sandboxed_resource_files(root, root, &mut discovered, 0, 64);
                discovered.sort();
                for rel in discovered {
                    let mime = if rel.ends_with(".tsv") {
                        "text/tab-separated-values"
                    } else {
                        "text/plain"
                    };
                    resources.push(McpResourceDescriptor {
                        uri: format!("nmr://file/{root_idx}/{rel}"),
                        name: rel.clone(),
                        description: format!(
                            "Sandboxed NMR interchange file '{rel}' in root[{root_idx}]"
                        ),
                        mime_type: mime.to_string(),
                    });
                }
            }
        }

        Ok(json!({ "resources": resources }))
    }

    fn rpc_resources_read(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.rpc_resources_read_inner(params)
        }));
        match caught {
            Ok(res) => res,
            Err(_) => Err(JsonRpcError {
                code: ERR_INTERNAL_ERROR,
                message:
                    "internal panic caught while executing resources/read; server state preserved"
                        .to_string(),
                data: None,
            }),
        }
    }

    fn rpc_resources_read_inner(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let obj = require_params_object(params, "resources/read")?;
        let Some(uri) = obj.get("uri").and_then(Value::as_str) else {
            return Err(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: "resources/read requires string parameter 'uri'".to_string(),
                data: None,
            });
        };

        if self.test_panic_probe_enabled && uri == "nmr://__test_panic_probe" {
            panic!(
                "simulated internal resources/read panic for MCP catch_unwind guard verification"
            );
        }

        if uri == "nmr://workspace/policy" {
            let root_labels: Vec<String> = self
                .policy
                .allowed_roots()
                .iter()
                .enumerate()
                .map(|(idx, p)| {
                    let base = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("workspace");
                    format!("root[{idx}]:{base}")
                })
                .collect();
            let text = serde_json::to_string_pretty(&json!({
                "access_mode": self.policy.access_mode().as_str(),
                "allowed_roots_count": self.policy.allowed_roots().len(),
                "allowed_root_labels": root_labels,
            }))
            .unwrap_or_default();
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text,
                }]
            }));
        }

        if uri == "nmr://catalog/experiments" {
            let mut rules_map = Map::new();
            for &exp in &ALL_EXPERIMENT_NAMES {
                if let Some(rules) = experiment_rules(exp) {
                    let entries: Vec<Value> = rules
                        .iter()
                        .map(|&(atom, offset, sign)| {
                            json!({ "atom": atom, "residue_offset": offset, "sign": sign })
                        })
                        .collect();
                    rules_map.insert(exp.to_string(), Value::Array(entries));
                }
            }
            let text = serde_json::to_string_pretty(&json!({
                "backbone_experiments": EXPERIMENT_NAMES,
                "all_supported_experiments": ALL_EXPERIMENT_NAMES,
                "triple_resonance_rules": rules_map,
                "solvers": ["standard", "evo-graph", "bayes-sa"],
                "problem_regimes": ["globular-triple-resonance", "idp-13c", "paramagnetic", "methyl-trosy"],
            }))
            .unwrap_or_default();
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text,
                }]
            }));
        }

        if uri == "nmr://workspace/inventory" {
            let Some(primary_root) = self.policy.allowed_roots().first() else {
                return Err(McpSecurityError::new(
                    McpSecurityErrorKind::NoAllowedRoots,
                    "cannot read nmr://workspace/inventory without an allowed workspace root",
                )
                .to_json_rpc_error());
            };
            let inv = classify_nmr_workspace(primary_root).map_err(|e| JsonRpcError {
                code: ERR_INTERNAL_ERROR,
                message: e,
                data: None,
            })?;
            let text = serde_json::to_string_pretty(&inv).unwrap_or_default();
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text,
                }]
            }));
        }

        if let Some(rest) = uri.strip_prefix("nmr://file/") {
            let (root_idx, rel_path) = match rest.split_once('/') {
                Some((idx_str, rel)) => {
                    let idx = idx_str.parse::<usize>().map_err(|_| JsonRpcError {
                        code: ERR_INVALID_PARAMS,
                        message: format!("invalid root index in resource URI '{uri}'"),
                        data: None,
                    })?;
                    (idx, rel)
                }
                None => (0usize, rest),
            };
            let Some(root) = self.policy.allowed_roots().get(root_idx) else {
                return Err(JsonRpcError {
                    code: ERR_RESOURCE_NOT_FOUND,
                    message: format!("workspace root index {root_idx} does not exist"),
                    data: None,
                });
            };
            // Validate lexical & credential rules on `rel_path` first, then resolve inside `root`.
            validate_lexical_components(Path::new(rel_path)).map_err(|e| e.to_json_rpc_error())?;
            let single_root_policy = McpSecurityPolicy {
                allowed_roots: vec![root.clone()],
                access_mode: McpAccessMode::ReadOnly,
                hide_write_tools_in_read_only: false,
            };
            let resolved = single_root_policy
                .resolve_sandboxed_path(rel_path)
                .map_err(|e| e.to_json_rpc_error())?;
            let content =
                read_bounded_regular_file_to_string(&resolved, rel_path, MAX_RESOURCE_READ_BYTES)
                    .map_err(|tool_err| {
                    let kind = tool_err
                        .structured_content
                        .as_ref()
                        .and_then(|v| v.get("error"))
                        .and_then(|e| e.get("kind"))
                        .and_then(Value::as_str)
                        .unwrap_or("io_error");
                    let msg = tool_err
                        .structured_content
                        .as_ref()
                        .and_then(|v| v.get("error"))
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .unwrap_or("failed to read bounded regular resource file")
                        .to_string();
                    let code = match kind {
                        "special_file_rejected" | "file_too_large" => ERR_INVALID_PARAMS,
                        "io_error" => ERR_RESOURCE_NOT_FOUND,
                        _ => ERR_INTERNAL_ERROR,
                    };
                    JsonRpcError {
                        code,
                        message: msg,
                        data: None,
                    }
                })?;
            let mime = if rel_path.ends_with(".tsv") {
                "text/tab-separated-values"
            } else {
                "text/plain"
            };
            return Ok(json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": mime,
                    "text": content,
                }]
            }));
        }

        Err(JsonRpcError {
            code: ERR_RESOURCE_NOT_FOUND,
            message: format!("unknown resource URI '{uri}'"),
            data: None,
        })
    }

    fn rpc_prompts_list(&self) -> Result<Value, JsonRpcError> {
        Ok(json!({ "prompts": builtin_prompt_descriptors() }))
    }

    fn rpc_prompts_get(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.rpc_prompts_get_inner(params)
        }));
        match caught {
            Ok(res) => res,
            Err(_) => Err(JsonRpcError {
                code: ERR_INTERNAL_ERROR,
                message:
                    "internal panic caught while executing prompts/get; server state preserved"
                        .to_string(),
                data: None,
            }),
        }
    }

    fn rpc_prompts_get_inner(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let obj = require_params_object(params, "prompts/get")?;
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return Err(JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: "prompts/get requires string parameter 'name'".to_string(),
                data: None,
            });
        };
        if self.test_panic_probe_enabled && name == "__test_panic_probe" {
            panic!("simulated internal prompts/get panic for MCP catch_unwind guard verification");
        }
        let args: Map<String, Value> = match obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => {
                return Err(JsonRpcError {
                    code: ERR_INVALID_PARAMS,
                    message: "prompts/get 'arguments' must be a JSON object".to_string(),
                    data: None,
                });
            }
        };

        let prompt_result = build_spectroscopist_prompt(name, &args)?;
        serde_json::to_value(prompt_result).map_err(|e| JsonRpcError {
            code: ERR_INTERNAL_ERROR,
            message: format!("failed to serialize prompt result: {e}"),
            data: None,
        })
    }

    // ========================================================================
    // Built-In NMR Tool Implementations (`T15.1` & `T15.3`)
    // ========================================================================

    fn tool_inspect_nmr_directory(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let decode_pulprog = args
            .get("decode_pulprog")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };

        let inventory = match classify_nmr_workspace(&resolved) {
            Ok(inv) => inv,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "classify_error",
                    structured_parse_error("classify_error", &e),
                );
            }
        };

        // `21F:B9`: every directory/file name, `##$PULPROG=`, `##TITLE=` and axis label below is
        // attacker-controllable workspace content. Register the raw values as taint (so they are
        // also scrubbed from any prose warnings/notes) and emit allowlisted forms only.
        self.taint_path(&inventory.root_name);
        let experiments_json: Vec<Value> = inventory
            .experiments
            .iter()
            .map(|exp| {
                self.taint_path(&exp.relative_path);
                self.taint_path(&exp.display_name);
                if let Some(ref pp) = exp.pulse_program {
                    self.taint(pp);
                }
                if let Some(ref t) = exp.title {
                    self.taint(t);
                }
                let axes: Vec<Value> = exp
                    .axes
                    .iter()
                    .map(|ax| {
                        self.taint(&ax.label);
                        self.taint(&ax.nucleus);
                        json!({
                            "label": sanitize_untrusted_label(&ax.label),
                            "nucleus": sanitize_untrusted_label(&ax.nucleus),
                            "points": ax.points,
                            "sw_ppm": ax.sw_ppm,
                            "carrier_ppm": ax.carrier_ppm,
                            "obs_mhz": ax.obs_mhz,
                            "quadrature": ax.quadrature,
                        })
                    })
                    .collect();
                json!({
                    "relative_path": sanitize_untrusted_path_label(&exp.relative_path),
                    "display_name": sanitize_untrusted_path_label(&exp.display_name),
                    "vendor": exp.vendor,
                    "dimensionality": exp.dimensionality,
                    "data_state": exp.data_state,
                    "spectrometer_mhz": exp.spectrometer_mhz,
                    "axes": axes,
                    "quadrature_badge": exp.quadrature_badge,
                    "nus": exp.nus,
                    "pulse_class": exp.pulse_class,
                    "pulse_program": exp.pulse_program.as_deref().map(sanitize_untrusted_pulse_program_name),
                    "title": exp.title.as_deref().map(sanitize_untrusted_label),
                    "raw_signal_bytes": exp.raw_signal_bytes,
                    "processed_bytes": exp.processed_bytes,
                    "selected_by_default": exp.selected_by_default,
                    "notes": exp.notes,
                })
            })
            .collect();
        let auxiliary_json: Vec<Value> = inventory
            .auxiliary_files
            .iter()
            .map(|aux| {
                self.taint_path(&aux.relative_path);
                json!({
                    "relative_path": sanitize_untrusted_path_label(&aux.relative_path),
                    "vendor": aux.vendor,
                    "total_bytes": aux.total_bytes,
                    "summary": aux.summary,
                })
            })
            .collect();

        let mut pulprog_reports = Vec::new();
        let mut report_for = |rel: &str,
                              interp: &crate::pulprog::PulprogInterpretation,
                              full: bool| {
            // Harvest everything parsed from `acqus` / `pulseprogram` (defines, includes, shapes,
            // CPD programs, nuclei) except the interpreter's own prose warnings.
            self.taint_serialized(interp);
            self.taint(&interp.pulse_program_name);
            let mut row = json!({
                "relative_path": sanitize_untrusted_path_label(rel),
                "vendor": interp.vendor,
                "pulse_program": sanitize_untrusted_pulse_program_name(&interp.pulse_program_name),
                "dimensionality": interp.dimensionality,
                "pseudo_3d_order": interp.pseudo_3d_order,
                "pseudo_3d_list_kind": interp.pseudo_3d_list_kind.as_deref().map(sanitize_untrusted_label),
                "warnings": interp.warnings,
            });
            if full {
                row["transfer_graph"] = json!(interp.transfer_graph);
            } else {
                row["deduced_family"] = json!(interp.transfer_graph.deduced_family);
            }
            pulprog_reports.push(row);
        };
        if decode_pulprog && resolved.is_dir() {
            if let Ok(interp) = interpret_experiment_dir(&resolved) {
                report_for(".", &interp, true);
            } else {
                for exp in inventory.experiments.iter().take(16) {
                    let sub = resolved.join(&exp.relative_path);
                    if sub.is_dir() {
                        if let Ok(interp) = interpret_experiment_dir(&sub) {
                            report_for(&exp.relative_path, &interp, false);
                        }
                    }
                }
            }
        }

        McpCallToolResult::ok_json(&json!({
            "workspace_path": self.policy.relativize_display_path(&resolved),
            "root_name": sanitize_untrusted_path_label(&inventory.root_name),
            "problem_regime": inventory.problem_regime,
            "secondary_regimes": inventory.secondary_regimes,
            "experiment_count": inventory.experiments.len(),
            "experiments": experiments_json,
            "auxiliary_files": auxiliary_json,
            "missing_input_hints": inventory.missing_input_hints,
            "pulprog_interpretations": pulprog_reports,
        }))
    }

    fn tool_read_nmrstar_summary(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let entity = args.get("entity").and_then(Value::as_str);

        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let display_lbl = self.policy.relativize_display_path(&resolved);
        let text = match read_bounded_regular_file_to_string(
            &resolved,
            &display_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };

        let ref_data = match read_star_str_all_atoms(&text, entity) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "nmrstar_parse_error",
                    structured_parse_error("nmrstar_parse_error", &e),
                );
            }
        };

        self.taint_reference(&ref_data);
        let n_res = ref_data.sequence.len();
        let n_prolines = ref_data.sequence.iter().filter(|r| *r == "PRO").count();
        let n_assignable_amides = (1..n_res)
            .filter(|&i| ref_data.sequence[i] != "PRO")
            .count();

        let mut per_atom_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut backbone_shifts = 0usize;
        let mut sidechain_shifts = 0usize;
        let mut residues_with_bb = vec![false; n_res];

        for &(res_idx, ref atom) in ref_data.shifts.keys() {
            *per_atom_counts.entry(atom.clone()).or_insert(0) += 1;
            if ATOMS.contains(&atom.as_str()) {
                backbone_shifts += 1;
                if res_idx < n_res {
                    residues_with_bb[res_idx] = true;
                }
            } else {
                sidechain_shifts += 1;
            }
        }

        let mut ambiguity_counts: BTreeMap<String, usize> = BTreeMap::new();
        for &code in ref_data.ambiguity_codes.values() {
            *ambiguity_counts.entry(code.to_string()).or_insert(0) += 1;
        }

        let n_res_with_bb = residues_with_bb.iter().filter(|&&b| b).count();
        let bb_completeness = if n_res > 0 {
            (n_res_with_bb as f64) / (n_res as f64)
        } else {
            0.0
        };
        let seq_id_range = match (ref_data.seq_ids.first(), ref_data.seq_ids.last()) {
            (Some(&lo), Some(&hi)) => json!([lo, hi]),
            _ => Value::Null,
        };

        McpCallToolResult::ok_json(&json!({
            "path": self.policy.relativize_display_path(&resolved),
            "sequence_length": n_res,
            "one_letter_sequence": ref_data.one_letter(),
            "seq_id_range": seq_id_range,
            "n_prolines": n_prolines,
            "n_assignable_amides": n_assignable_amides,
            "total_shifts": ref_data.shifts.len(),
            "backbone_shifts": backbone_shifts,
            "sidechain_shifts": sidechain_shifts,
            "residues_with_backbone_shifts": n_res_with_bb,
            "backbone_completeness_fraction": bb_completeness,
            "per_atom_counts": per_atom_counts,
            "ambiguity_code_counts": ambiguity_counts,
        }))
    }

    fn tool_read_peak_list_summary(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };

        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let display_lbl = self.policy.relativize_display_path(&resolved);
        let text = match read_bounded_regular_file_to_string(
            &resolved,
            &display_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };

        let peaks = match read_peaks_str(&text) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "peak_parse_error",
                    structured_parse_error("peak_parse_error", &e),
                );
            }
        };

        #[derive(Default)]
        struct ExpAcc {
            count: usize,
            pos: usize,
            neg: usize,
            with_c: usize,
            with_h2: usize,
            with_height: usize,
            h_min: Option<f64>,
            h_max: Option<f64>,
            n_min: Option<f64>,
            n_max: Option<f64>,
            c_min: Option<f64>,
            c_max: Option<f64>,
        }

        let mut by_exp: BTreeMap<String, ExpAcc> = BTreeMap::new();
        for p in &peaks {
            let acc = by_exp.entry(p.exp.clone()).or_default();
            acc.count += 1;
            if p.sign >= 0 {
                acc.pos += 1;
            } else {
                acc.neg += 1;
            }
            acc.h_min = Some(acc.h_min.map_or(p.h, |m| m.min(p.h)));
            acc.h_max = Some(acc.h_max.map_or(p.h, |m| m.max(p.h)));
            acc.n_min = Some(acc.n_min.map_or(p.n, |m| m.min(p.n)));
            acc.n_max = Some(acc.n_max.map_or(p.n, |m| m.max(p.n)));
            if let Some(c) = p.c {
                acc.with_c += 1;
                acc.c_min = Some(acc.c_min.map_or(c, |m| m.min(c)));
                acc.c_max = Some(acc.c_max.map_or(c, |m| m.max(c)));
            }
            if p.h2.is_some() {
                acc.with_h2 += 1;
            }
            if p.height.is_some() || p.volume.is_some() {
                acc.with_height += 1;
            }
        }

        let mut exp_summaries = Map::new();
        for (exp, acc) in &by_exp {
            let dims = if acc.with_c > 0 && acc.with_h2 > 0 {
                3
            } else if acc.with_c > 0 || acc.with_h2 > 0 {
                if exp == "C13HSQC" || exp == "AROM_C13HSQC" {
                    2
                } else {
                    3
                }
            } else {
                2
            };
            exp_summaries.insert(
                exp.clone(),
                json!({
                    "count": acc.count,
                    "dimensions": dims,
                    "positive_peaks": acc.pos,
                    "negative_peaks": acc.neg,
                    "has_intensities": acc.with_height > 0,
                    "has_h2": acc.with_h2 > 0,
                    "h_ppm_range": [acc.h_min, acc.h_max],
                    "n_ppm_range": [acc.n_min, acc.n_max],
                    "c_ppm_range": [acc.c_min, acc.c_max],
                }),
            );
        }

        let has_hsqc = by_exp
            .keys()
            .any(|e| crate::spinsystems::root_hsqc_priority(e).is_some());
        let has_3d_triple = by_exp.keys().any(|e| {
            is_backbone_experiment(e) && crate::spinsystems::root_hsqc_priority(e).is_none()
        });
        let (spin_system_count, root_warnings) = if has_hsqc {
            match crate::spinsystems::build_spin_systems_with_options(
                &peaks,
                &Tolerances::default(),
                4,
                false,
                crate::spinsystems::SpinSystemBuildOptions::default(),
            ) {
                Ok(rep) => (Some(rep.systems.len()), rep.warnings),
                Err(_) => (None, Vec::new()),
            }
        } else {
            (None, Vec::new())
        };

        let mut payload = json!({
            "path": self.policy.relativize_display_path(&resolved),
            "total_peaks": peaks.len(),
            "experiment_count": by_exp.len(),
            "experiments": exp_summaries,
            "is_backbone_ready": has_hsqc && has_3d_triple,
            "assembled_spin_systems": spin_system_count,
        });
        if !root_warnings.is_empty() {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("warnings".to_string(), json!(root_warnings));
            }
        }
        McpCallToolResult::ok_json(&payload)
    }

    fn tool_evaluate_dataset_qc(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_peaks_path) = args.get("peaks_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'peaks_path'",
            );
        };
        let resolved_peaks = match self.policy.resolve_sandboxed_path(raw_peaks_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let peaks_lbl = self.policy.relativize_display_path(&resolved_peaks);
        let peaks_text = match read_bounded_regular_file_to_string(
            &resolved_peaks,
            &peaks_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };
        let peaks = match read_peaks_str(&peaks_text) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "peak_parse_error",
                    structured_parse_error("peak_parse_error", &e),
                );
            }
        };

        let (seq3, seq_ids): (Vec<String>, Vec<i32>) =
            if let Some(seq_text) = args.get("sequence").and_then(Value::as_str) {
                match crate::sequence::parse_sequence_text(seq_text, 1) {
                    Ok(pair) => pair,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "sequence_parse_error",
                            structured_parse_error("sequence_parse_error", &e),
                        );
                    }
                }
            } else if let Some(star_raw) = args.get("star_path").and_then(Value::as_str) {
                let resolved_star = match self.policy.resolve_sandboxed_path(star_raw) {
                    Ok(p) => p,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let star_lbl = self.policy.relativize_display_path(&resolved_star);
                let star_text = match read_bounded_regular_file_to_string(
                    &resolved_star,
                    &star_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match read_star_str_all_atoms(&star_text, None) {
                    Ok(r) => (r.sequence, r.seq_ids),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "nmrstar_parse_error",
                            structured_parse_error("nmrstar_parse_error", &e),
                        );
                    }
                }
            } else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "evaluate_dataset_qc requires either 'sequence' or 'star_path'",
                );
            };

        for rn in &seq3 {
            self.taint(rn);
        }
        let (systems, qc_root_warnings) = match crate::spinsystems::build_spin_systems_with_options(
            &peaks,
            &Tolerances::default(),
            3,
            false,
            crate::spinsystems::SpinSystemBuildOptions::default(),
        ) {
            Ok(rep) => (rep.systems, rep.warnings),
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "spin_system_error",
                    structured_parse_error("spin_system_error", &e),
                );
            }
        };

        let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let priors = Priors::bmrb();
        let score_cfg = ScoreConfig {
            seq_ids: (!seq_ids.is_empty()).then_some(seq_ids),
            ..ScoreConfig::default()
        };
        let base_detailed = estimate_reference_offsets_detailed(&systems, &seq3, &priors);
        let (_, offsets) = prepare_scoring_priors(&systems, &seq3, &priors, &score_cfg);
        let detailed_offsets = sync_detailed_reference_offsets(&offsets, &base_detailed);
        let anneal_cfg = AnnealConfig {
            runs: 16,
            steps_per_system: 1500,
            seed,
            ..AnnealConfig::default()
        };

        let mut assign_res = assign(&systems, &seq3, &priors, &score_cfg, &anneal_cfg);
        let qc = evaluate_dataset_qc(
            Some(&peaks),
            &systems,
            &seq3,
            &priors,
            &score_cfg,
            &assign_res,
            Some(&detailed_offsets),
        );
        apply_dataset_qc_to_assignments(&mut assign_res, &qc);

        // Summarize intensity / SNR proxy and root-to-3D linewidth/registration drift.
        let mut heights: Vec<f64> = peaks
            .iter()
            .filter_map(|p| p.height.map(f64::abs))
            .filter(|&h| h > 0.0 && h.is_finite())
            .collect();
        heights.sort_by(|a, b| a.total_cmp(b));
        let snr_proxy = if heights.len() >= 4 {
            let p10 = heights[heights.len() / 10];
            let p50 = heights[heights.len() / 2];
            let p90 = heights[(heights.len() * 9) / 10];
            Some(json!({
                "peaks_with_intensity": heights.len(),
                "p10_height": p10,
                "median_height": p50,
                "p90_height": p90,
                "dynamic_range_p90_over_p10": if p10 > 0.0 { p90 / p10 } else { 0.0 },
            }))
        } else {
            None
        };

        let n_assigned = assign_res.position.iter().filter(|&&k| k >= 0).count();
        let n_high_conf = assign_res
            .confidence
            .iter()
            .zip(assign_res.position.iter())
            .filter(|&(&c, &k)| k >= 0 && c >= 0.80)
            .count();

        let mut qc_payload = json!({
            "peaks_path": self.policy.relativize_display_path(&resolved_peaks),
            "verdict": qc.verdict.as_str(),
            "confidence_scale": qc.confidence_scale,
            "confidence_cap": qc.confidence_cap,
            "protein_hc_gate_triggered": qc.protein_hc_gate_triggered,
            "warn_sub_hc_uncalibrated": qc.warn_sub_hc_uncalibrated,
            "completeness": {
                "n_sequence_residues": seq3.len(),
                "n_assignable_amides": qc.n_assignable_amides,
                "n_amide_hsqc_roots": qc.n_amide_hsqc_roots,
                "hsqc_3d_support_frac": qc.hsqc_3d_support_frac,
                "supported_roots_per_assignable": qc.supported_roots_per_assignable,
                "aliphatic_support_frac": qc.aliphatic_support_frac,
                "resolved_bidir_aliphatic_frac": qc.resolved_bidir_aliphatic_frac,
                "connectivity_frac": qc.connectivity_frac,
                "corroborated_connectivity_frac": qc.corroborated_connectivity_frac,
                "n_assigned": n_assigned,
                "n_high_confidence_ge_0_80": n_high_conf,
            },
            "linewidth_and_registration": {
                "hsqc_3d_rms_dh_ppm": qc.hsqc_3d_rms_dh_ppm,
                "hsqc_3d_rms_dn_ppm": qc.hsqc_3d_rms_dn_ppm,
                "hsqc_multiplicity_ratio": qc.hsqc_multiplicity_ratio,
                "offset_consistency_ok": qc.offset_consistency_ok,
            },
            "intensity_snr_summary": snr_proxy,
            "gate_warnings": qc.reasons,
            "qc_report": qc,
        });
        if !qc_root_warnings.is_empty() {
            if let Some(obj) = qc_payload.as_object_mut() {
                obj.insert("warnings".to_string(), json!(qc_root_warnings));
            }
        }
        McpCallToolResult::ok_json(&qc_payload)
    }

    fn tool_predict_homolog_free_torsions(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_star_path) = args.get("star_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'star_path'",
            );
        };
        let resolved_star = match self.policy.resolve_sandboxed_path(raw_star_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let star_lbl = self.policy.relativize_display_path(&resolved_star);
        let star_text = match read_bounded_regular_file_to_string(
            &resolved_star,
            &star_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };
        let shifts = match read_star_str_all_atoms(&star_text, None) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "nmrstar_parse_error",
                    structured_parse_error("nmrstar_parse_error", &e),
                );
            }
        };

        self.taint_reference(&shifts);
        let parse_str_list = |key: &str| -> Vec<String> {
            args.get(key)
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };

        let query = HomologFirewallQuery {
            query_pdb_ids: parse_str_list("exclude_pdb_ids"),
            query_bmrb_ids: parse_str_list("exclude_bmrb_ids"),
            query_uniprot_id: args
                .get("exclude_uniprot_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_family_id: args
                .get("exclude_family_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_topology_id: args
                .get("exclude_topology_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_ca_coords: None,
        };

        // Never permit relaxing the <= 25% HomologFirewall cutoff via MCP arguments.
        let requested_cutoff = args
            .get("max_seq_identity")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_FIREWALL_MAX_SEQ_IDENTITY);
        if requested_cutoff > DEFAULT_FIREWALL_MAX_SEQ_IDENTITY + 1e-9 {
            return McpCallToolResult::domain_error(
                "homolog_firewall_violation",
                format!(
                    "requested max_seq_identity ({requested_cutoff:.3}) exceeds mandatory HomologFirewall ceiling ({DEFAULT_FIREWALL_MAX_SEQ_IDENTITY:.2})"
                ),
            );
        }
        let max_seq_id = requested_cutoff.clamp(0.05, DEFAULT_FIREWALL_MAX_SEQ_IDENTITY);
        let include_chi1 = args
            .get("include_chi1")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let firewall = HomologFirewall::new(query).with_max_seq_identity(max_seq_id);
        let mut report = firewall.predict(&shifts);
        if !include_chi1 {
            for r in &mut report.residues {
                r.chi1_deg = None;
                r.chi1_std_deg = None;
            }
        }

        let n_good = report
            .residues
            .iter()
            .filter(|r| r.class == TorsionPredictionClass::Good)
            .count();
        let n_dynamic = report
            .residues
            .iter()
            .filter(|r| r.class == TorsionPredictionClass::Dynamic)
            .count();
        let n_ambiguous = report
            .residues
            .iter()
            .filter(|r| r.class == TorsionPredictionClass::Ambiguous)
            .count();
        let n_unassigned = report
            .residues
            .iter()
            .filter(|r| r.class == TorsionPredictionClass::Unassigned)
            .count();

        McpCallToolResult::ok_json(&json!({
            "star_path": self.policy.relativize_display_path(&resolved_star),
            "n_residues": report.residues.len(),
            "n_good": n_good,
            "n_dynamic": n_dynamic,
            "n_ambiguous": n_ambiguous,
            "n_unassigned": n_unassigned,
            "include_chi1": include_chi1,
            "enforced_max_seq_identity": max_seq_id,
            "max_retained_seq_identity": report.max_retained_seq_identity,
            "excluded_templates_count": report.excluded_template_ids.len(),
            "exclusion_list_sha256": report.exclusion_list_sha256,
            "shift_offsets_ppm": report.shift_offsets,
            "residues": report.residues,
        }))
    }

    fn tool_write_curated_peak_tsv(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Err(sec) = self.policy.require_write_access("write_curated_peak_tsv") {
            return sec.to_tool_error_result();
        }
        let Some(raw_out) = args.get("output_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'output_path'",
            );
        };
        let resolved_out = match self
            .policy
            .resolve_sandboxed_write_path(raw_out, "write_curated_peak_tsv")
        {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };

        let source_peaks: Vec<Peak> =
            if let Some(tsv_text) = args.get("peaks_tsv").and_then(Value::as_str) {
                match read_peaks_str(tsv_text) {
                    Ok(p) => p,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "peak_parse_error",
                            structured_parse_error("peak_parse_error", &e),
                        );
                    }
                }
            } else if let Some(src_path) = args.get("source_peaks_path").and_then(Value::as_str) {
                let resolved_src = match self.policy.resolve_sandboxed_path(src_path) {
                    Ok(p) => p,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let src_lbl = self.policy.relativize_display_path(&resolved_src);
                let src_text = match read_bounded_regular_file_to_string(
                    &resolved_src,
                    &src_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match read_peaks_str(&src_text) {
                    Ok(p) => p,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "peak_parse_error",
                            structured_parse_error("peak_parse_error", &e),
                        );
                    }
                }
            } else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "write_curated_peak_tsv requires 'peaks_tsv' or 'source_peaks_path'",
                );
            };

        let excluded_indices: Vec<usize> = args
            .get("exclude_indices")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();

        let allowed_exps: Option<Vec<String>> = args
            .get("filter_experiments")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_ascii_uppercase())
                    .collect()
            });

        let total_before = source_peaks.len();
        let curated: Vec<Peak> = source_peaks
            .into_iter()
            .enumerate()
            .filter(|(idx, p)| {
                !excluded_indices.contains(idx)
                    && allowed_exps
                        .as_ref()
                        .is_none_or(|exps| exps.contains(&p.exp))
            })
            .map(|(_, p)| p)
            .collect();

        if let Some(parent) = resolved_out.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                return McpCallToolResult::domain_error(
                    "io_error",
                    structured_parse_error("io_error", &e.to_string()),
                );
            }
        }
        if let Err(e) = write_peaks(&resolved_out, &curated) {
            return McpCallToolResult::domain_error(
                "io_error",
                structured_parse_error("io_error", &e),
            );
        }
        let out_lbl = self.policy.relativize_display_path(&resolved_out);
        let written_bytes =
            read_bounded_regular_file_bytes(&resolved_out, &out_lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                .unwrap_or_default();

        McpCallToolResult::ok_json(&json!({
            "output_path": self.policy.relativize_display_path(&resolved_out),
            "source_peaks": total_before,
            "written_peaks": curated.len(),
            "excluded_peaks": total_before.saturating_sub(curated.len()),
            "sha256": sha256_hex(&written_bytes),
        }))
    }

    fn tool_project_inspect(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let lbl = self.policy.relativize_display_path(&resolved);
        let bytes = match read_bounded_regular_file_bytes(&resolved, &lbl, MAX_MCP_PROJECT_BYTES) {
            Ok(b) => b,
            Err(err_res) => return err_res,
        };
        let manifest = match inspect_project_bytes(&bytes) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let spectra_json: Vec<Value> = manifest
            .spectra
            .iter()
            .map(|s| {
                let (storage_kind, byte_len, relative_path, recipe_kind) = match &s.storage {
                    AssetStorage::Embedded { byte_len, .. } => {
                        ("embedded", Some(*byte_len), None, None)
                    }
                    AssetStorage::Linked { relative_path, .. } => (
                        "linked",
                        None,
                        Some(sanitize_untrusted_path_label(relative_path)),
                        None,
                    ),
                    AssetStorage::RegenerateFromRecipe { recipe } => (
                        "recipe",
                        None,
                        None,
                        Some(strip_forbidden_project_text(&recipe.kind, 128)),
                    ),
                };
                json!({
                    "id": strip_forbidden_project_text(&s.id, 128),
                    "title": strip_forbidden_project_text(&s.title, 256),
                    "experiment": strip_forbidden_project_text(&s.experiment, 64),
                    "dims": s.dims,
                    "sha256": s.sha256,
                    "storage_kind": storage_kind,
                    "byte_len": byte_len,
                    "relative_path": relative_path,
                    "recipe_kind": recipe_kind,
                })
            })
            .collect();
        let authors: Vec<String> = manifest
            .authors
            .iter()
            .map(|a| strip_forbidden_project_text(a, 128))
            .collect();
        let tags: Vec<String> = manifest
            .tags
            .iter()
            .map(|t| strip_forbidden_project_text(t, 64))
            .collect();

        McpCallToolResult::ok_json(&json!({
            "path": lbl,
            "sha256": sha256_hex(&bytes),
            "schema_version": manifest.schema_version,
            "project_id": strip_forbidden_project_text(&manifest.project_id, 128),
            "title": strip_forbidden_project_text(&manifest.title, 256),
            "description": strip_forbidden_project_text(&manifest.description, 1024),
            "authors": authors,
            "tags": tags,
            "created_utc": strip_forbidden_project_text(&manifest.created_utc, 64),
            "updated_utc": strip_forbidden_project_text(&manifest.updated_utc, 64),
            "ferric_version": strip_forbidden_project_text(&manifest.ferric_version, 64),
            "kind": manifest.kind,
            "storage_mode": manifest.storage_mode,
            "spectra_count": manifest.spectra_count,
            "total_embedded_bytes": manifest.total_embedded_bytes,
            "has_small_molecule": manifest.has_small_molecule,
            "sequence_len": manifest.sequence_len,
            "peak_count": manifest.peak_count,
            "assignment_count": manifest.assignment_count,
            "provenance_count": manifest.provenance.len(),
            "spectra": spectra_json,
        }))
    }

    fn tool_project_list_starters(&self, _args: &Map<String, Value>) -> McpCallToolResult {
        let starters = builtin_starting_points();
        McpCallToolResult::ok_json(&json!({
            "count": starters.len(),
            "starters": starters,
        }))
    }

    fn tool_project_diff(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_a) = args.get("path_a").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path_a'",
            );
        };
        let Some(raw_b) = args.get("path_b").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path_b'",
            );
        };
        let resolved_a = match self.policy.resolve_sandboxed_path(raw_a) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let resolved_b = match self.policy.resolve_sandboxed_path(raw_b) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let lbl_a = self.policy.relativize_display_path(&resolved_a);
        let lbl_b = self.policy.relativize_display_path(&resolved_b);
        let bytes_a =
            match read_bounded_regular_file_bytes(&resolved_a, &lbl_a, MAX_MCP_PROJECT_BYTES) {
                Ok(b) => b,
                Err(err_res) => return err_res,
            };
        let bytes_b =
            match read_bounded_regular_file_bytes(&resolved_b, &lbl_b, MAX_MCP_PROJECT_BYTES) {
                Ok(b) => b,
                Err(err_res) => return err_res,
            };
        let proj_a = match load_project_bytes(&bytes_a) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let proj_b = match load_project_bytes(&bytes_b) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let diff = diff_projects(&proj_a, &proj_b);
        let metadata_changes: Vec<Value> = diff
            .metadata_changes
            .iter()
            .map(|c| {
                json!({
                    "field": c.field,
                    "before": strip_forbidden_project_text(&c.before, 256),
                    "after": strip_forbidden_project_text(&c.after, 256),
                })
            })
            .collect();
        let spectra_modified: Vec<Value> = diff
            .spectra_modified
            .iter()
            .map(|s| {
                let changes: Vec<String> = s
                    .changes
                    .iter()
                    .map(|c| strip_forbidden_project_text(c, 256))
                    .collect();
                json!({
                    "id": strip_forbidden_project_text(&s.id, 128),
                    "changes": changes,
                })
            })
            .collect();
        let spectra_added: Vec<String> = diff
            .spectra_added
            .iter()
            .map(|id| strip_forbidden_project_text(id, 128))
            .collect();
        let spectra_removed: Vec<String> = diff
            .spectra_removed
            .iter()
            .map(|id| strip_forbidden_project_text(id, 128))
            .collect();
        let session_summary: Vec<String> = diff
            .session_summary
            .iter()
            .map(|s| strip_forbidden_project_text(s, 256))
            .collect();

        McpCallToolResult::ok_json(&json!({
            "path_a": lbl_a,
            "path_b": lbl_b,
            "is_empty": diff.is_empty(),
            "metadata_changes": metadata_changes,
            "spectra_added": spectra_added,
            "spectra_removed": spectra_removed,
            "spectra_modified": spectra_modified,
            "session_changed": diff.session_changed,
            "session_summary": session_summary,
            "molecule_changed": diff.molecule_changed,
            "provenance_added": diff.provenance_added,
            "provenance_removed": diff.provenance_removed,
        }))
    }

    fn tool_project_export_share_link(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let base_url = match args.get("base_url") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                let lower = trimmed.to_ascii_lowercase();
                let allowed_scheme = lower.starts_with("https://") || lower.starts_with("http://");
                if trimmed.is_empty() {
                    None
                } else if trimmed
                    .bytes()
                    .any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
                    || !allowed_scheme
                {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "invalid 'base_url': must be an http:// or https:// URL without whitespace or control characters",
                    );
                } else {
                    Some(trimmed.split('#').next().unwrap_or(trimmed).to_string())
                }
            }
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'base_url' must be a string",
                );
            }
        };

        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let lbl = self.policy.relativize_display_path(&resolved);
        let bytes = match read_bounded_regular_file_bytes(&resolved, &lbl, MAX_MCP_PROJECT_BYTES) {
            Ok(b) => b,
            Err(err_res) => return err_res,
        };
        let project = match load_project_bytes(&bytes) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let encoded = match encode_share_fragment(&project) {
            Ok(enc) => enc,
            Err(ProjectError::ShareFragmentTooLarge { len, max }) => {
                return McpCallToolResult::domain_error(
                    "share_fragment_too_large",
                    format!("share fragment is {len} bytes, exceeding hard limit of {max} bytes"),
                );
            }
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let url = match base_url {
            Some(base) => format!("{base}{}", encoded.fragment),
            None => encoded.fragment.clone(),
        };
        McpCallToolResult::ok_json(&json!({
            "path": lbl,
            "fragment": encoded.fragment,
            "url": url,
            "byte_len": encoded.byte_len,
            "exceeds_warn_threshold": encoded.exceeds_warn_threshold,
            "warn_threshold_bytes": SHARE_FRAGMENT_WARN_BYTES,
            "max_bytes": SHARE_FRAGMENT_MAX_BYTES,
        }))
    }

    fn tool_project_create(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Err(sec) = self.policy.require_write_access("project_create") {
            return sec.to_tool_error_result();
        }
        let Some(raw_out) = args.get("output_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'output_path'",
            );
        };
        let overwrite = match parse_mcp_overwrite_flag(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let resolved_out = match self
            .policy
            .resolve_sandboxed_write_path(raw_out, "project_create")
        {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let existed = fs::symlink_metadata(&resolved_out).is_ok();
        if existed && !overwrite {
            return McpCallToolResult::domain_error(
                "already_exists",
                "output file already exists; pass overwrite=true to replace it",
            );
        }

        let is_template = match args.get("template") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'template' must be a boolean",
                );
            }
        };
        let mode = match args.get("mode") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match parse_mcp_storage_mode(s) {
                Ok(m) => Some(m),
                Err(msg) => return McpCallToolResult::domain_error("invalid_arguments", msg),
            },
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'mode' must be a string",
                );
            }
        };
        let title_opt = match args.get("title") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(strip_forbidden_project_text(s.trim(), 256)),
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'title' must be a string",
                );
            }
        };
        let starter_opt = match args.get("starter_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.trim().to_string()),
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'starter_id' must be a string",
                );
            }
        };

        let stem = resolved_out
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("project");
        let project_id = sanitize_mcp_project_id(stem);
        let mut project = if let Some(starter_id) = starter_opt.as_deref() {
            let mut p = match load_builtin_starting_point(starter_id) {
                Ok(p) => p,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "project_error",
                        sanitize_mcp_error_message(&e.to_string()),
                    );
                }
            };
            p.project_id = project_id;
            p.provenance.push(ProvenanceEvent {
                timestamp_utc: String::new(),
                actor: None,
                action: "project_create_from_starter".to_string(),
                input_sha256: Vec::new(),
                output_sha256: None,
                tool_version: crate::VERSION.to_string(),
                note: Some(format!(
                    "created via MCP from starter '{}'",
                    sanitize_untrusted_label(starter_id)
                )),
            });
            p
        } else {
            let default_title = title_opt.as_deref().unwrap_or(stem);
            let mut p = FerricProject::new(
                project_id,
                default_title,
                crate::session::WorkbenchSessionState::default(),
            );
            p.provenance.push(ProvenanceEvent {
                timestamp_utc: String::new(),
                actor: None,
                action: "project_create".to_string(),
                input_sha256: Vec::new(),
                output_sha256: None,
                tool_version: crate::VERSION.to_string(),
                note: Some("created empty project via MCP".to_string()),
            });
            p
        };
        project.kind = if is_template {
            ProjectKind::Template
        } else {
            ProjectKind::Project
        };
        if let Some(t) = title_opt {
            if !t.is_empty() {
                project.title = t;
            }
        }
        if let Some(m) = mode {
            project.storage_mode = m;
        }
        project.sync_manifest();

        let bytes = match save_project_bytes(&project) {
            Ok(b) => b,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        if let Err(err_res) = write_project_atomic_mcp(&resolved_out, &bytes, overwrite) {
            return err_res;
        }
        McpCallToolResult::ok_json(&json!({
            "output_path": self.policy.relativize_display_path(&resolved_out),
            "project_id": project.project_id,
            "title": project.title,
            "kind": project.kind,
            "storage_mode": project.storage_mode,
            "byte_len": bytes.len(),
            "sha256": sha256_hex(&bytes),
            "overwritten": existed && overwrite,
        }))
    }

    fn tool_project_sanitize(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Err(sec) = self.policy.require_write_access("project_sanitize") {
            return sec.to_tool_error_result();
        }
        let Some(raw_in) = args.get("input_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'input_path'",
            );
        };
        let Some(raw_out) = args.get("output_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'output_path'",
            );
        };
        let overwrite = match parse_mcp_overwrite_flag(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let blind_review = match parse_optional_bool_arg(args, "blind_review", false) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let strip_absolute_paths = match parse_optional_bool_arg(args, "strip_absolute_paths", true)
        {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let strip_private_notes = match parse_optional_bool_arg(args, "strip_private_notes", true) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let strip_authors = match parse_optional_bool_arg(args, "strip_authors", blind_review) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let strip_timestamps = match parse_optional_bool_arg(args, "strip_timestamps", blind_review)
        {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };

        let resolved_in = match self.policy.resolve_sandboxed_path(raw_in) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let resolved_out = match self
            .policy
            .resolve_sandboxed_write_path(raw_out, "project_sanitize")
        {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let existed = fs::symlink_metadata(&resolved_out).is_ok();
        if existed && !overwrite {
            return McpCallToolResult::domain_error(
                "already_exists",
                "output file already exists; pass overwrite=true to replace it",
            );
        }

        let in_lbl = self.policy.relativize_display_path(&resolved_in);
        let in_bytes =
            match read_bounded_regular_file_bytes(&resolved_in, &in_lbl, MAX_MCP_PROJECT_BYTES) {
                Ok(b) => b,
                Err(err_res) => return err_res,
            };
        let project = match load_project_bytes(&in_bytes) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        let opts = SanitizeOptions {
            strip_absolute_paths,
            strip_authors,
            strip_timestamps,
            strip_private_notes,
            strip_title: blind_review,
        };
        let sanitized = project.sanitize_for_sharing(opts);
        let out_bytes = match save_project_bytes(&sanitized) {
            Ok(b) => b,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "project_error",
                    sanitize_mcp_error_message(&e.to_string()),
                );
            }
        };
        if let Err(err_res) = write_project_atomic_mcp(&resolved_out, &out_bytes, overwrite) {
            return err_res;
        }
        McpCallToolResult::ok_json(&json!({
            "input_path": in_lbl,
            "output_path": self.policy.relativize_display_path(&resolved_out),
            "blind_review": blind_review,
            "options": {
                "strip_absolute_paths": strip_absolute_paths,
                "strip_authors": strip_authors,
                "strip_timestamps": strip_timestamps,
                "strip_private_notes": strip_private_notes,
            },
            "byte_len": out_bytes.len(),
            "sha256": sha256_hex(&out_bytes),
            "overwritten": existed && overwrite,
        }))
    }

    fn tool_export_nmrstar_shifts(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Err(sec) = self.policy.require_write_access("export_nmrstar_shifts") {
            return sec.to_tool_error_result();
        }
        let Some(raw_out) = args.get("output_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'output_path'",
            );
        };
        let resolved_out = match self
            .policy
            .resolve_sandboxed_write_path(raw_out, "export_nmrstar_shifts")
        {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };

        let mut confidence_map: BTreeMap<usize, f64> = BTreeMap::new();
        let mut ref_data: Reference =
            if let Some(src_star) = args.get("source_star_path").and_then(Value::as_str) {
                let resolved_src = match self.policy.resolve_sandboxed_path(src_star) {
                    Ok(p) => p,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let src_lbl = self.policy.relativize_display_path(&resolved_src);
                let src_text = match read_bounded_regular_file_to_string(
                    &resolved_src,
                    &src_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match read_star_str_all_atoms(&src_text, None) {
                    Ok(r) => r,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "nmrstar_parse_error",
                            structured_parse_error("nmrstar_parse_error", &e),
                        );
                    }
                }
            } else if let Some(seq_str) = args.get("sequence").and_then(Value::as_str) {
                let first_seq_id = args
                    .get("first_seq_id")
                    .and_then(Value::as_i64)
                    .unwrap_or(1) as i32;
                let (seq3, seq_ids) =
                    match crate::sequence::parse_sequence_text(seq_str, first_seq_id) {
                        Ok(pair) => pair,
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "sequence_parse_error",
                                structured_parse_error("sequence_parse_error", &e),
                            );
                        }
                    };
                Reference::new(seq3, seq_ids)
            } else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "export_nmrstar_shifts requires 'source_star_path' or 'sequence'",
                );
            };

        if let Some(shift_entries) = args.get("shifts").and_then(Value::as_array) {
            for entry in shift_entries {
                let Some(obj) = entry.as_object() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "each item in 'shifts' must be an object {seq_id, atom, val}",
                    );
                };
                let Some(seq_id_i64) = obj.get("seq_id").and_then(Value::as_i64) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "shift entry missing integer 'seq_id'",
                    );
                };
                let seq_id = seq_id_i64 as i32;
                let Some(atom) = obj.get("atom").and_then(Value::as_str) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "shift entry missing string 'atom'",
                    );
                };
                let Some(val) = obj
                    .get("val")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "shift entry missing finite numeric 'val'",
                    );
                };
                let Some(res_idx) = ref_data.seq_ids.iter().position(|&s| s == seq_id) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("shift entry seq_id={seq_id} is outside sequence numbering"),
                    );
                };
                ref_data
                    .shifts
                    .insert((res_idx, atom.trim().to_ascii_uppercase()), val);
                if let Some(conf) = obj
                    .get("confidence")
                    .and_then(Value::as_f64)
                    .filter(|c| c.is_finite())
                {
                    confidence_map.insert(res_idx, conf.clamp(0.0, 1.0));
                }
            }
        }

        self.taint_reference(&ref_data);
        if let Some(parent) = resolved_out.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                return McpCallToolResult::domain_error(
                    "io_error",
                    structured_parse_error("io_error", &e.to_string()),
                );
            }
        }

        let header = args.get("header_comment").and_then(Value::as_str);
        let conf_opt = (!confidence_map.is_empty()).then_some(&confidence_map);
        if let Err(e) = write_star_with_header(&resolved_out, &ref_data, conf_opt, header) {
            return McpCallToolResult::domain_error(
                "io_error",
                structured_parse_error("io_error", &e),
            );
        }
        let out_lbl = self.policy.relativize_display_path(&resolved_out);
        let written_bytes =
            read_bounded_regular_file_bytes(&resolved_out, &out_lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                .unwrap_or_default();

        McpCallToolResult::ok_json(&json!({
            "output_path": self.policy.relativize_display_path(&resolved_out),
            "n_residues": ref_data.sequence.len(),
            "n_shifts_written": ref_data.shifts.len(),
            "sha256": sha256_hex(&written_bytes),
        }))
    }

    fn collect_sandboxed_input_paths(
        &self,
        args: &Map<String, Value>,
    ) -> Result<Vec<PathBuf>, McpCallToolResult> {
        let mut raw_paths: Vec<String> = Vec::new();
        if let Some(p) = args.get("path").and_then(Value::as_str) {
            if !p.trim().is_empty() {
                raw_paths.push(p.to_string());
            }
        }
        if let Some(arr) = args.get("paths").and_then(Value::as_array) {
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "every entry in 'paths' must be a string",
                    ));
                };
                if !s.trim().is_empty() {
                    raw_paths.push(s.to_string());
                }
            }
        }
        if raw_paths.is_empty() {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "requires non-empty string 'path' or array 'paths'",
            ));
        }
        let mut resolved = Vec::with_capacity(raw_paths.len());
        for raw in &raw_paths {
            match self.policy.resolve_sandboxed_path(raw) {
                Ok(p) => resolved.push(p),
                Err(sec) => return Err(sec.to_tool_error_result()),
            }
        }
        Ok(resolved)
    }

    fn tool_fit_relaxation_or_exchange(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(mode_raw) = args.get("mode").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'mode' ('relaxation', 'cest', or 'cpmg')",
            );
        };
        let resolved_paths = match self.collect_sandboxed_input_paths(args) {
            Ok(p) => p,
            Err(err_res) => return err_res,
        };
        let display_paths: Vec<String> = resolved_paths
            .iter()
            .map(|p| self.policy.relativize_display_path(p))
            .collect();

        let mode = mode_raw.trim().to_ascii_lowercase();
        match mode.as_str() {
            "relaxation" | "r1" | "r2" => {
                let first = &resolved_paths[0];
                let first_lbl = &display_paths[0];
                let text = match read_bounded_regular_file_to_string(
                    first,
                    first_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                let is_nef = first
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("nef"));
                let ds = if is_nef {
                    match parse_relax_series_nef_str(&text) {
                        Ok(d) => d,
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "relax_parse_error",
                                structured_parse_error("relax_parse_error", &e),
                            );
                        }
                    }
                } else {
                    match parse_relax_series_tsv_str(&text) {
                        Ok(d) => d,
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "relax_parse_error",
                                structured_parse_error("relax_parse_error", &e),
                            );
                        }
                    }
                };
                self.taint_serialized(&ds);
                let mc_replicates = args
                    .get("mc_replicates")
                    .and_then(Value::as_u64)
                    .unwrap_or(200)
                    .min(2000) as usize;
                let seed = args
                    .get("seed")
                    .and_then(Value::as_u64)
                    .unwrap_or(20_261_302);
                let cfg = ExpFitConfig {
                    mc_replicates,
                    seed,
                    ..ExpFitConfig::default()
                };
                let inputs = decay_inputs_from_series(&ds);
                let fits = match fit_decay_batch_cpu(&inputs, &cfg) {
                    Ok(f) => f,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "relax_fit_error",
                            structured_parse_error("relax_fit_error", &e),
                        );
                    }
                };
                let mean_rate = if fits.is_empty() {
                    0.0
                } else {
                    fits.iter().map(|f| f.rate).sum::<f64>() / (fits.len() as f64)
                };
                let residue_rows: Vec<Value> = fits
                    .iter()
                    .map(|f| {
                        json!({
                            "seq_id": f.seq_id,
                            "res_name": f.res_name,
                            "rate_s_inv": f.rate,
                            "sigma_rate_fisher": f.sigma_rate_fisher,
                            "sigma_rate_mc": f.sigma_rate_mc,
                            "rate_ci95": f.rate_ci95,
                            "i0": f.i0,
                            "chi2": f.chi2,
                            "dof": f.dof,
                            "used_three_param": f.used_three_param,
                        })
                    })
                    .collect();

                McpCallToolResult::ok_json(&json!({
                    "mode": "relaxation",
                    "paths": display_paths,
                    "experiment_kind": format!("{:?}", ds.experiment_kind),
                    "field_mhz": ds.field_mhz,
                    "n_residues": fits.len(),
                    "mean_rate_s_inv": mean_rate,
                    "mc_replicates": mc_replicates,
                    "residues": residue_rows,
                }))
            }
            "cest" | "dest" => {
                let mut profiles = Vec::new();
                for (p, disp) in resolved_paths.iter().zip(display_paths.iter()) {
                    let text = match read_bounded_regular_file_to_string(
                        p,
                        disp,
                        MAX_MCP_PHASE21_TEXT_BYTES,
                    ) {
                        Ok(t) => t,
                        Err(err_res) => return err_res,
                    };
                    match read_cest_profiles_tsv(&text) {
                        Ok(mut parsed) => profiles.append(&mut parsed),
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "cest_parse_error",
                                structured_parse_error("cest_parse_error", &e),
                            );
                        }
                    }
                }
                self.taint_serialized(&profiles);
                let compute_chi2_surface = args
                    .get("compute_chi2_surface")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let cfg = CestFitConfig {
                    compute_chi2_surface,
                    ..CestFitConfig::default()
                };
                let fit = match fit_cest_global_cpu(&profiles, &cfg) {
                    Ok(r) => r,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "cest_fit_error",
                            structured_parse_error("cest_fit_error", &e),
                        );
                    }
                };
                McpCallToolResult::ok_json(&json!({
                    "mode": "cest",
                    "paths": display_paths,
                    "n_profiles": profiles.len(),
                    "n_residues": fit.residues.len(),
                    "p_b": fit.p_b,
                    "p_b_err": fit.p_b_err,
                    "k_ex_s_inv": fit.k_ex_s_inv,
                    "k_ex_err": fit.k_ex_err,
                    "k_ab_s_inv": fit.k_ab_s_inv,
                    "k_ba_s_inv": fit.k_ba_s_inv,
                    "total_chi2": fit.total_chi2,
                    "reduced_chi2": fit.reduced_chi2,
                    "dof": fit.dof,
                    "converged": fit.converged,
                    "residues": fit.residues,
                }))
            }
            "cpmg" => {
                let mut series = Vec::new();
                for (p, disp) in resolved_paths.iter().zip(display_paths.iter()) {
                    let text = match read_bounded_regular_file_to_string(
                        p,
                        disp,
                        MAX_MCP_PHASE21_TEXT_BYTES,
                    ) {
                        Ok(t) => t,
                        Err(err_res) => return err_res,
                    };
                    match read_cpmg_series_tsv(&text) {
                        Ok(mut parsed) => series.append(&mut parsed),
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "cpmg_parse_error",
                                structured_parse_error("cpmg_parse_error", &e),
                            );
                        }
                    }
                }
                let model = match args.get("cpmg_model").and_then(Value::as_str) {
                    Some(lbl) => match CpmgModel::from_str_label(lbl) {
                        Ok(m) => m,
                        Err(e) => {
                            return McpCallToolResult::domain_error(
                                "invalid_arguments",
                                structured_parse_error("invalid_arguments", &e),
                            );
                        }
                    },
                    None => CpmgModel::Baldwin2014,
                };
                self.taint_serialized(&series);
                let cfg = CpmgFitConfig {
                    model,
                    ..CpmgFitConfig::default()
                };
                let fit = match fit_cpmg_global_cpu(&series, &cfg) {
                    Ok(r) => r,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "cpmg_fit_error",
                            structured_parse_error("cpmg_fit_error", &e),
                        );
                    }
                };
                McpCallToolResult::ok_json(&json!({
                    "mode": "cpmg",
                    "model": fit.model.as_str(),
                    "paths": display_paths,
                    "n_series": series.len(),
                    "n_residues": fit.residues.len(),
                    "p_b": fit.p_b,
                    "p_b_err": fit.p_b_err,
                    "k_ex_s_inv": fit.k_ex_s_inv,
                    "k_ex_err": fit.k_ex_err,
                    "k_ab_s_inv": fit.k_ab_s_inv,
                    "k_ba_s_inv": fit.k_ba_s_inv,
                    "total_chi2": fit.total_chi2,
                    "reduced_chi2": fit.reduced_chi2,
                    "dof": fit.dof,
                    "converged": fit.converged,
                    "residues": fit.residues,
                }))
            }
            _ => McpCallToolResult::domain_error(
                "invalid_arguments",
                "unsupported mode (expected 'relaxation', 'cest', or 'cpmg')",
            ),
        }
    }

    fn tool_track_csp_titration(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let nucleus_mode = args
            .get("nucleus_mode")
            .and_then(Value::as_str)
            .unwrap_or("amide")
            .trim()
            .to_ascii_lowercase();
        if nucleus_mode != "amide" && nucleus_mode != "methyl" {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "unsupported nucleus_mode (expected 'amide' or 'methyl')",
            );
        }

        let apo_peaks: Vec<AssignedAmidePeak> =
            if let Some(raw_star) = args.get("apo_star_path").and_then(Value::as_str) {
                let resolved_star = match self.policy.resolve_sandboxed_path(raw_star) {
                    Ok(p) => p,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let star_lbl = self.policy.relativize_display_path(&resolved_star);
                let star_text = match read_bounded_regular_file_to_string(
                    &resolved_star,
                    &star_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                let ref_data = match read_star_str_all_atoms(&star_text, None) {
                    Ok(r) => r,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "nmrstar_parse_error",
                            structured_parse_error("nmrstar_parse_error", &e),
                        );
                    }
                };
                self.taint_reference(&ref_data);
                let mut out = Vec::new();
                for (res_idx, res_name) in ref_data.sequence.iter().enumerate() {
                    if nucleus_mode == "amide" && res_name == "PRO" {
                        continue;
                    }
                    let seq_id = ref_data
                        .seq_ids
                        .get(res_idx)
                        .copied()
                        .unwrap_or((res_idx + 1) as i32);
                    let h_opt = ref_data
                        .shifts
                        .get(&(res_idx, "H".to_string()))
                        .or_else(|| ref_data.shifts.get(&(res_idx, "HN".to_string())))
                        .copied();
                    let het_opt = if nucleus_mode == "methyl" {
                        ref_data
                            .shifts
                            .get(&(res_idx, "CD1".to_string()))
                            .or_else(|| ref_data.shifts.get(&(res_idx, "CG1".to_string())))
                            .or_else(|| ref_data.shifts.get(&(res_idx, "CB".to_string())))
                            .copied()
                    } else {
                        ref_data.shifts.get(&(res_idx, "N".to_string())).copied()
                    };
                    if let (Some(h_ppm), Some(n_ppm)) = (h_opt, het_opt) {
                        out.push(AssignedAmidePeak {
                            seq_index: res_idx,
                            seq_id,
                            res_name: res_name.clone(),
                            h_ppm,
                            n_ppm,
                        });
                    }
                }
                out
            } else if let Some(raw_apo_tsv) = args.get("apo_peaks_path").and_then(Value::as_str) {
                let resolved_apo = match self.policy.resolve_sandboxed_path(raw_apo_tsv) {
                    Ok(p) => p,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let apo_lbl = self.policy.relativize_display_path(&resolved_apo);
                let text = match read_bounded_regular_file_to_string(
                    &resolved_apo,
                    &apo_lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match parse_assigned_apo_peaks_tsv(&text) {
                    Ok(p) => p,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "apo_parse_error",
                            structured_parse_error("apo_parse_error", &e),
                        );
                    }
                }
            } else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "track_csp_titration requires either 'apo_star_path' or 'apo_peaks_path'",
                );
            };

        if apo_peaks.is_empty() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "zero assigned apo peaks extracted from reference file",
            );
        }
        self.taint_serialized(&apo_peaks);

        let Some(steps_arr) = args.get("steps").and_then(Value::as_array) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "track_csp_titration requires non-empty array 'steps'",
            );
        };
        if steps_arr.is_empty() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "track_csp_titration 'steps' array must contain at least one titration point",
            );
        }

        let mut steps = Vec::with_capacity(steps_arr.len());
        for (idx, item) in steps_arr.iter().enumerate() {
            let Some(obj) = item.as_object() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("steps[{idx}] must be a JSON object"),
                );
            };
            let Some(raw_step_path) = obj.get("peaks_path").and_then(Value::as_str) else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("steps[{idx}] requires string 'peaks_path'"),
                );
            };
            let resolved_step = match self.policy.resolve_sandboxed_path(raw_step_path) {
                Ok(p) => p,
                Err(sec) => return sec.to_tool_error_result(),
            };
            let Some(protein_conc_um) = obj
                .get("protein_conc_um")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
            else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("steps[{idx}] requires positive finite 'protein_conc_um'"),
                );
            };
            let Some(ligand_conc_um) = obj
                .get("ligand_conc_um")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
            else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("steps[{idx}] requires non-negative finite 'ligand_conc_um'"),
                );
            };
            let label = obj
                .get("label")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("step_{}", idx + 1));

            let step_lbl = self.policy.relativize_display_path(&resolved_step);
            let step_text = match read_bounded_regular_file_to_string(
                &resolved_step,
                &step_lbl,
                MAX_MCP_PHASE21_TEXT_BYTES,
            ) {
                Ok(t) => t,
                Err(err_res) => return err_res,
            };
            let step_peaks_raw = match read_peaks_str(&step_text) {
                Ok(pk) => pk,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "peak_parse_error",
                        structured_parse_error("peak_parse_error", &e),
                    );
                }
            };
            let step_peaks: Vec<UnassignedHsqcPeak> = step_peaks_raw
                .iter()
                .map(|p| UnassignedHsqcPeak {
                    h_ppm: p.h,
                    n_ppm: p.c.unwrap_or(p.n),
                })
                .collect();
            steps.push(UnassignedTitrationStep {
                label,
                protein_conc_um,
                ligand_conc_um,
                peaks: step_peaks,
            });
        }

        let max_step_csp_ppm = args
            .get("max_step_csp_ppm")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.45);
        let n_mc = args
            .get("n_mc")
            .and_then(Value::as_u64)
            .unwrap_or(200)
            .min(2000) as usize;
        let mc_seed = args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(20_261_306);
        let cfg = CspAnalysisConfig {
            max_step_csp_ppm,
            n_mc,
            mc_seed,
            ..CspAnalysisConfig::default()
        };

        let trajectories = if nucleus_mode == "methyl" {
            match track_methyl_hmqc_trajectories(&apo_peaks, &steps, &cfg) {
                Ok(t) => t,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "csp_track_error",
                        structured_parse_error("csp_track_error", &e),
                    );
                }
            }
        } else {
            match track_titration_trajectories(&apo_peaks, &steps, &cfg) {
                Ok(t) => t,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "csp_track_error",
                        structured_parse_error("csp_track_error", &e),
                    );
                }
            }
        };

        let fit = match fit_csp_global_kd(&trajectories, &cfg) {
            Ok(f) => f,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "csp_fit_error",
                    structured_parse_error("csp_fit_error", &e),
                );
            }
        };

        McpCallToolResult::ok_json(&json!({
            "nucleus_mode": nucleus_mode,
            "n_apo_peaks": apo_peaks.len(),
            "n_steps": steps.len(),
            "global_kd_um": fit.global_kd_um,
            "global_kd_sd_um": fit.global_kd_sd_um,
            "global_kd_ci95_um": [fit.global_kd_ci95_low_um, fit.global_kd_ci95_high_um],
            "global_naive_mm_kd_um": fit.global_naive_mm_kd_um,
            "global_reduced_chi2": fit.global_reduced_chi2,
            "thresholds": fit.thresholds,
            "residue_fits": fit.residue_fits,
        }))
    }

    fn tool_analyze_nmr1d_spectrum(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        if !resolved.is_dir() {
            let lbl = self.policy.relativize_display_path(&resolved);
            if let Err(err_res) =
                validate_regular_file_before_read(&resolved, &lbl, MAX_MCP_STRUCTURE_BYTES)
            {
                return err_res;
            }
        }
        let mhz_override = args
            .get("mhz")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0);
        let mut spec = match load_processed_spectrum_1d(&resolved, mhz_override) {
            Ok(s) => s,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "nmr1d_load_error",
                    structured_parse_error("nmr1d_load_error", &e),
                );
            }
        };

        self.taint(&spec.name);
        if let Some(ref file_solvent) = spec.solvent {
            self.taint(file_solvent);
        }
        let solvent_opt = args
            .get("solvent")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| spec.solvent.clone());
        let mut calibration_offset_ppm: Option<f64> = None;
        if args
            .get("calibrate_solvent")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            if let Some(ref solv) = solvent_opt {
                match auto_calibrate_solvent_1d(&mut spec, solv, 0.25) {
                    Ok(off) => calibration_offset_ppm = Some(off),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "solvent_calibration_error",
                            structured_parse_error("solvent_calibration_error", &e),
                        );
                    }
                }
            }
        }

        let noise_sigma = estimate_noise_sigma_1d(&spec);
        let min_snr = args
            .get("min_snr")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(6.0);
        let pick_cfg = PeakPickConfig1D {
            min_snr,
            ..PeakPickConfig1D::default()
        };
        let picked = pick_peaks_1d(&spec, &pick_cfg);

        let deconvolve = args
            .get("deconvolve")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let deconv_opt = if deconvolve {
            let dcfg = DeconvolveConfig1D {
                pick_config: pick_cfg,
                ..DeconvolveConfig1D::default()
            };
            Some(deconvolve_spectrum_1d(&spec, &dcfg))
        } else {
            None
        };

        let match_imp = args
            .get("match_impurities")
            .and_then(Value::as_bool)
            .unwrap_or(solvent_opt.is_some());
        let mut impurity_hits = Vec::new();
        if match_imp {
            if let Some(ref solv) = solvent_opt {
                let nuc = spec.experiment.nucleus();
                for pk in picked.iter().take(64) {
                    for m in match_trace_impurities(solv, &nuc, pk.ppm, 0.03) {
                        impurity_hits.push(json!({
                            "observed_ppm": pk.ppm,
                            "compound": m.entry.compound,
                            "site": m.entry.site,
                            "reference_ppm": m.entry.ppm,
                            "delta_ppm": m.delta_ppm,
                        }));
                    }
                }
            }
        }

        let mut multiplet_reports = Vec::new();
        let mut reported_signals = Vec::new();
        if let Some(reg_arr) = args.get("multiplet_regions").and_then(Value::as_array) {
            let ppm_vec: Vec<f64> = (0..spec.len()).map(|i| spec.ppm_at(i)).collect();
            let mcfg = MultipletConfig::default();
            for (idx, item) in reg_arr.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("multiplet_regions[{idx}] must be a JSON object"),
                    );
                };
                let (Some(lo), Some(hi)) = (
                    obj.get("low_ppm")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                    obj.get("high_ppm")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                ) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!(
                            "multiplet_regions[{idx}] requires finite 'low_ppm' and 'high_ppm'"
                        ),
                    );
                };
                let proton_count = obj
                    .get("proton_count")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                let label = obj.get("label").and_then(Value::as_str).map(str::to_string);
                match analyze_multiplet_region(
                    &ppm_vec,
                    &spec.real,
                    lo,
                    hi,
                    spec.axis.obs_mhz,
                    &mcfg,
                ) {
                    Ok(ana) => {
                        reported_signals.push(ReportedSignal::from_analysis(
                            &ana,
                            proton_count,
                            label.clone(),
                        ));
                        multiplet_reports.push(json!({
                            "label": label,
                            "center_ppm": ana.center_ppm,
                            "range_ppm": [ana.range_ppm.0, ana.range_ppm.1],
                            "class": format!("{:?}", ana.class),
                            "couplings_hz": ana.couplings.iter().map(|c| c.j_hz).collect::<Vec<_>>(),
                            "proton_count": proton_count,
                        }));
                    }
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "multiplet_analysis_error",
                            structured_parse_error("multiplet_analysis_error", &e.to_string()),
                        );
                    }
                }
            }
        }

        let journal_report = if !reported_signals.is_empty() {
            let style = match args
                .get("journal_style")
                .and_then(Value::as_str)
                .unwrap_or("acs")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "joc" => PublicationStyle::Joc,
                "rsc" => PublicationStyle::Rsc,
                "nature" => PublicationStyle::Nature,
                _ => PublicationStyle::Acs,
            };
            let report_nuc = ReportNucleus::from_ascii_token(spec.experiment.nucleus().as_str())
                .unwrap_or(ReportNucleus::H1);
            let jrep = JournalNmrReport {
                nucleus: report_nuc,
                proton_decoupled: matches!(
                    spec.experiment,
                    crate::nmr1d::Experiment1DKind::Carbon13Decoupled
                ),
                mhz: spec.axis.obs_mhz,
                solvent: solvent_opt.clone().unwrap_or_else(|| "CDCl3".to_string()),
                signals: reported_signals,
            };
            Some(format_journal_nmr_report(&jrep, style, TextEncoding::Ascii))
        } else {
            None
        };

        McpCallToolResult::ok_json(&json!({
            "path": self.policy.relativize_display_path(&resolved),
            "name": spec.name,
            "nucleus": spec.experiment.nucleus().as_str(),
            "obs_mhz": spec.axis.obs_mhz,
            "n_points": spec.len(),
            "solvent": solvent_opt,
            "calibration_offset_ppm": calibration_offset_ppm,
            "noise_sigma": noise_sigma,
            "picked_peak_count": picked.len(),
            "deconvolved_peak_count": deconv_opt.as_ref().map(|d| d.peaks.len()),
            "deconvolved_peaks": deconv_opt.as_ref().map(|d| &d.peaks),
            "residual_rmsd": deconv_opt.as_ref().map(|d| d.residual_rmsd),
            "impurity_matches": impurity_hits,
            "multiplets": multiplet_reports,
            "journal_report_ascii": journal_report,
        }))
    }

    fn tool_fit_dosy_diffusion(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };

        let solvent = match parse_dosy_solvent_arg(
            args.get("solvent").and_then(Value::as_str).unwrap_or("D2O"),
        ) {
            Ok(s) => s,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    structured_parse_error("invalid_arguments", &e),
                );
            }
        };
        let temperature_k = args
            .get("temperature_k")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 150.0 && *v < 450.0)
            .unwrap_or(298.15);
        let compactness = match parse_dosy_compactness_arg(
            args.get("compactness_class")
                .and_then(Value::as_str)
                .unwrap_or("small-molecule"),
        ) {
            Ok(c) => c,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    structured_parse_error("invalid_arguments", &e),
                );
            }
        };

        if resolved.is_dir() {
            let exp_params = match read_bruker_dosy_dir(&resolved, &BrukerDosyOverrides::default())
                .or_else(|_| read_varian_dosy_dir(&resolved, &VarianDosyOverrides::default()))
            {
                Ok(p) => p,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "dosy_parse_error",
                        structured_parse_error("dosy_parse_error", &e.to_string()),
                    );
                }
            };
            self.taint_serialized(&exp_params);
            return McpCallToolResult::ok_json(&json!({
                "path": self.policy.relativize_display_path(&resolved),
                "mode": "directory_schedule",
                "n_gradient_steps": exp_params.b_values_s_m2.len(),
                "b_values_s_m2": exp_params.b_values_s_m2,
                "experiment_params": exp_params,
            }));
        }

        let dosy_lbl = self.policy.relativize_display_path(&resolved);
        let text = match read_bounded_regular_file_to_string(
            &resolved,
            &dosy_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };
        let parsed: McpDosyInputJson = match serde_json::from_str(&text) {
            Ok(d) => d,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "dosy_parse_error",
                    sanitize_serde_json_error("invalid DOSY JSON payload", &e),
                );
            }
        };
        let b_values = match parsed.resolve_b_values() {
            Ok(b) => b,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "dosy_physics_error",
                    structured_parse_error("dosy_physics_error", &e),
                );
            }
        };
        if parsed.peaks.is_empty() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "DOSY JSON dataset contains zero peak decay traces",
            );
        }
        for pk in &parsed.peaks {
            self.taint(&pk.label);
        }

        let max_components = args
            .get("max_components")
            .and_then(Value::as_u64)
            .unwrap_or(2)
            .clamp(1, 3) as usize;
        let criterion = match args
            .get("criterion")
            .and_then(Value::as_str)
            .unwrap_or("bic")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "aic" => ModelSelectionCriterion::Aic,
            "bic" => ModelSelectionCriterion::Bic,
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported DOSY criterion (expected 'bic' or 'aic')",
                );
            }
        };
        let bootstrap_samples = args
            .get("bootstrap_samples")
            .and_then(Value::as_u64)
            .unwrap_or(64)
            .min(500) as usize;
        let rng_seed = args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(20_261_404);
        let include_ilt = args
            .get("include_ilt")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let fit_cfg = DosyFitConfig {
            max_components,
            criterion,
            bootstrap_samples,
            rng_seed,
            ..DosyFitConfig::default()
        };
        let ilt_cfg = IltConfig::default();

        let mut peak_reports = Vec::with_capacity(parsed.peaks.len());
        for (pk_idx, pk) in parsed.peaks.iter().enumerate() {
            let sel = match fit_stejskal_tanner_multi(&b_values, &pk.intensities, &fit_cfg) {
                Ok(s) => s,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "dosy_fit_error",
                        format!(
                            "peak[{pk_idx}]: {}",
                            structured_parse_error("dosy_fit_error", &e.to_string())
                        ),
                    );
                }
            };
            let mut comps = Vec::with_capacity(sel.best_fit.components.len());
            for (c_idx, comp) in sel.best_fit.components.iter().enumerate() {
                let hydro =
                    estimate_hydrodynamics(comp.d_m2_s, solvent, temperature_k, compactness).ok();
                comps.push(json!({
                    "component_index": c_idx,
                    "amplitude": comp.amplitude,
                    "fraction": comp.fraction,
                    "d_m2_s": comp.d_m2_s,
                    "log10_d": comp.log10_d,
                    "ci95_d_m2_s": comp.ci95_d_m2_s,
                    "r_h_angstrom": hydro.as_ref().map(|h| h.r_h_angstrom),
                    "estimated_mw_da": hydro.as_ref().map(|h| h.estimated_mw_da),
                }));
            }
            let ilt_summary = if include_ilt {
                match solve_tikhonov_ilt(&b_values, &pk.intensities, &ilt_cfg) {
                    Ok(ilt) => Some(json!({
                        "selected_lambda": ilt.selected_lambda,
                        "modes": ilt.modes,
                        "caveat": ilt.caveat,
                    })),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "dosy_ilt_error",
                            format!(
                                "peak[{pk_idx}]: {}",
                                structured_parse_error("dosy_ilt_error", &e.to_string())
                            ),
                        );
                    }
                }
            } else {
                None
            };
            peak_reports.push(json!({
                "label": pk.label,
                "center_ppm": pk.center_ppm,
                "selected_k": sel.selected_k,
                "bic": sel.best_fit.bic,
                "aic": sel.best_fit.aic,
                "rmse": sel.best_fit.rmse,
                "components": comps,
                "ilt": ilt_summary,
            }));
        }

        McpCallToolResult::ok_json(&json!({
            "path": self.policy.relativize_display_path(&resolved),
            "solvent": solvent.label(),
            "temperature_k": temperature_k,
            "compactness_class": compactness.label(),
            "n_gradient_steps": b_values.len(),
            "n_peaks": peak_reports.len(),
            "ilt_caveat": include_ilt.then_some(ILT_ARTIFACT_CAVEAT),
            "peaks": peak_reports,
        }))
    }

    fn parse_optional_finite_f64(
        args: &Map<String, Value>,
        key: &str,
    ) -> Result<Option<f64>, McpCallToolResult> {
        match args.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() => Ok(Some(x)),
                _ => Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("argument '{key}' must be a finite number"),
                )),
            },
        }
    }

    fn load_sandboxed_reaction_series(
        &self,
        args: &Map<String, Value>,
        ref_ppm: Option<f64>,
    ) -> Result<(ReactionSeries, Option<SyntheticReactionGroundTruth>, String), McpCallToolResult>
    {
        let demo = match args.get("demo") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'demo' must be a boolean",
                ));
            }
        };
        let raw_path = match args.get("path") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'path' must be a string",
                ));
            }
        };

        if demo && raw_path.is_some() {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "specify either 'demo: true' or 'path', not both",
            ));
        }
        if !demo && raw_path.is_none() {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required input: set 'demo: true' or provide a sandboxed 'path'",
            ));
        }

        if demo {
            let cfg = SyntheticReactionConfig::default();
            let (mut series, truth) = synthesize_five_component_reaction(&cfg, 2.5e-3, 1.2e-3);
            if ref_ppm.is_some() {
                let align_cfg = IngestConfig {
                    ref_target_ppm: ref_ppm,
                    normalization: IngestNormalization::None,
                    ..IngestConfig::default()
                };
                normalize_and_align_series(&mut series, &align_cfg).map_err(|e| {
                    McpCallToolResult::domain_error(
                        "reaction_ingest_error",
                        structured_parse_error("reaction_ingest_error", &e),
                    )
                })?;
            }
            return Ok((series, Some(truth), "demo".to_string()));
        }

        let resolved = self
            .policy
            .resolve_sandboxed_path(raw_path.expect("checked above"))
            .map_err(|sec| sec.to_tool_error_result())?;
        let display_label = self.policy.relativize_display_path(&resolved);
        let ingest_cfg = IngestConfig {
            ref_target_ppm: ref_ppm,
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        };

        let series = if resolved.is_dir() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let limits = DirectoryIngestLimits {
                    max_depth: MAX_MCP_REACTION_DEPTH,
                    max_files: MAX_MCP_REACTION_FILES,
                    max_file_bytes: MAX_MCP_PHASE21_TEXT_BYTES,
                    max_total_bytes: MAX_MCP_REACTION_TOTAL_BYTES,
                    reject_symlinks: true,
                };
                // Enforce all directory/file/symlink/size caps directly on the open handles
                // inside `ingest_directory_series_bounded` to eliminate pre-validate -> read TOCTOU.
                ingest_directory_series_bounded(&resolved, &ingest_cfg, limits).map_err(|e| {
                    match e.kind {
                        DirectoryIngestErrorKind::SymlinkRejected => McpSecurityError::new(
                            McpSecurityErrorKind::SymlinkEscape,
                            format!(
                                "refusing to follow symlink inside reaction directory '{display_label}'"
                            ),
                        )
                        .to_tool_error_result(),
                        DirectoryIngestErrorKind::SpecialFileRejected => {
                            McpCallToolResult::domain_error(
                                "special_file_rejected",
                                format!(
                                    "refusing to read non-regular entry inside reaction directory '{display_label}'"
                                ),
                            )
                        }
                        DirectoryIngestErrorKind::FileCountExceeded => {
                            McpCallToolResult::domain_error(
                                "file_too_large",
                                format!(
                                    "reaction directory '{display_label}' exceeds maximum allowed file count ({MAX_MCP_REACTION_FILES})"
                                ),
                            )
                        }
                        DirectoryIngestErrorKind::TotalSizeExceeded => {
                            McpCallToolResult::domain_error(
                                "file_too_large",
                                format!(
                                    "reaction directory '{display_label}' exceeds maximum allowed total size ({MAX_MCP_REACTION_TOTAL_BYTES} bytes)"
                                ),
                            )
                        }
                        DirectoryIngestErrorKind::FileTooLarge => McpCallToolResult::domain_error(
                            "file_too_large",
                            format!(
                                "file inside reaction directory '{display_label}' exceeds maximum allowed size ({MAX_MCP_PHASE21_TEXT_BYTES} bytes)"
                            ),
                        ),
                        DirectoryIngestErrorKind::DepthExceeded => {
                            McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!(
                                    "reaction directory '{display_label}' exceeds maximum nesting depth ({MAX_MCP_REACTION_DEPTH})"
                                ),
                            )
                        }
                        DirectoryIngestErrorKind::Io | DirectoryIngestErrorKind::Parse => {
                            let safe = e
                                .message
                                .replace(&resolved.to_string_lossy().to_string(), &display_label);
                            McpCallToolResult::domain_error(
                                "reaction_ingest_error",
                                structured_parse_error("reaction_ingest_error", &safe),
                            )
                        }
                    }
                })?
            }
            #[cfg(target_arch = "wasm32")]
            {
                return Err(McpCallToolResult::domain_error(
                    "unsupported_platform",
                    "directory reaction ingest is unavailable on wasm32 targets",
                ));
            }
        } else {
            let text = read_bounded_regular_file_to_string(
                &resolved,
                &display_label,
                MAX_MCP_PHASE21_TEXT_BYTES,
            )?;
            let ext = resolved
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let looks_jcamp = matches!(ext.as_str(), "jdx" | "dx" | "jcamp")
                || text.lines().take(5).any(|l| {
                    l.trim_start().starts_with("##TITLE") || l.trim_start().starts_with("##JCAMP")
                });
            let series_label = resolved
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("reaction_series")
                .to_string();
            if looks_jcamp {
                ingest_stacked_jcamp_str(series_label, &text, &ingest_cfg)
            } else {
                ingest_stacked_csv_str(series_label, &text, 400.0, &ingest_cfg)
            }
            .map_err(|e| {
                McpCallToolResult::domain_error(
                    "reaction_ingest_error",
                    structured_parse_error("reaction_ingest_error", &e),
                )
            })?
        };

        self.taint(&series.label);
        for w in &series.warnings {
            self.taint(w);
        }
        Ok((series, None, display_label))
    }

    fn tool_reaction_detect_drift(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let ref_ppm = match Self::parse_optional_finite_f64(args, "ref_ppm") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let fdr = match Self::parse_optional_finite_f64(args, "fdr") {
            Ok(Some(alpha)) if alpha > 0.0 && alpha <= 1.0 => alpha,
            Ok(Some(_)) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'fdr' must be finite and in (0, 1]",
                );
            }
            Ok(None) => 0.05,
            Err(e) => return e,
        };

        let (series, truth, source) = match self.load_sandboxed_reaction_series(args, ref_ppm) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let mut drift_cfg = DriftDetectionConfig {
            fdr_alpha: fdr,
            ..DriftDetectionConfig::default()
        };
        if let Some(rp) = ref_ppm
            .or_else(|| truth.as_ref().map(|t| t.internal_std_ppm))
            .or(series.ref_target_ppm)
        {
            drift_cfg.excluded_windows_ppm.push((rp - 0.15, rp + 0.15));
        }

        let report = match detect_reacting_mixture_drift(&series, &drift_cfg) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "reaction_drift_error",
                    structured_parse_error("reaction_drift_error", &e),
                );
            }
        };
        self.taint(&report.series_label);
        McpCallToolResult::ok_json(&json!({
            "source": source,
            "report": report,
        }))
    }

    fn load_zz_exchange_tables(
        &self,
        args: &Map<String, Value>,
        allowed_keys: &[&str],
    ) -> Result<
        (
            Vec<crate::zz_exchange::ZzResidueDataset>,
            Vec<String>,
            crate::zz_exchange::ZzFitConfig,
        ),
        McpCallToolResult,
    > {
        use crate::zz_exchange::{
            parse_zz_intensity_table_with_warnings, EtaParameterization, ZzFitConfig,
            ZzPulseSequence,
        };
        for key in args.keys() {
            if !allowed_keys.contains(&key.as_str()) {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("unknown argument '{key}'"),
                ));
            }
        }
        let get_opt_str = |key: &str| -> Result<Option<&str>, McpCallToolResult> {
            match args.get(key) {
                None => Ok(None),
                Some(v) => v.as_str().map(Some).ok_or_else(|| {
                    McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("argument '{key}' must be a string"),
                    )
                }),
            }
        };
        let get_opt_f64 = |key: &str| -> Result<Option<f64>, McpCallToolResult> {
            match args.get(key) {
                None => Ok(None),
                Some(v) => match v.as_f64() {
                    Some(x) if x.is_finite() => Ok(Some(x)),
                    _ => Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("argument '{key}' must be a finite number"),
                    )),
                },
            }
        };

        let seq_raw = get_opt_str("pulse_sequence")?.unwrap_or("conventional");
        let seq = ZzPulseSequence::parse_label(seq_raw)
            .map_err(|e| McpCallToolResult::domain_error("invalid_arguments", e))?;
        let eta_raw = get_opt_str("eta_mode")?
            .unwrap_or("ratio")
            .trim()
            .to_ascii_lowercase();
        let is_fixed_ratio = matches!(eta_raw.as_str(), "fixed-ratio" | "fixed_ratio");
        let eta_ratio_opt = get_opt_f64("eta_ratio")?;
        let eta_ratio_sd_opt = get_opt_f64("eta_ratio_sd")?;
        if !is_fixed_ratio && (eta_ratio_opt.is_some() || eta_ratio_sd_opt.is_some()) {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "'eta_ratio' and 'eta_ratio_sd' are only valid when eta_mode='fixed-ratio'",
            ));
        }
        let eta_mode = match eta_raw.as_str() {
            "ratio" | "product-only" => EtaParameterization::Ratio,
            "shared-r1" | "shared_r1" => EtaParameterization::RatioSharedR1,
            "unit" => EtaParameterization::Unit,
            "fixed-ratio" | "fixed_ratio" => {
                let Some(r) = eta_ratio_opt else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "eta_mode='fixed-ratio' requires numeric 'eta_ratio' > 0",
                    ));
                };
                if !r.is_finite() || r <= 0.0 {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "eta_ratio must be finite and > 0",
                    ));
                }
                let sd = eta_ratio_sd_opt.unwrap_or(0.0);
                if !sd.is_finite() || sd < 0.0 {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "eta_ratio_sd must be finite and >= 0",
                    ));
                }
                EtaParameterization::FixedRatio {
                    eta_ratio: r,
                    eta_ratio_sd: sd,
                }
            }
            _ => {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported 'eta_mode' (expected ratio|fixed-ratio|shared-r1|unit)",
                ));
            }
        };
        let mc_reps = match args.get("mc_replicates") {
            None => 100usize,
            Some(v) => {
                let Some(n) = v.as_u64() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "argument 'mc_replicates' must be a non-negative integer",
                    ));
                };
                if n > 500 {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "argument 'mc_replicates' must be <= 500",
                    ));
                }
                n as usize
            }
        };
        let known_pb_over_pa = get_opt_f64("known_pb_over_pa")?;
        if let Some(r) = known_pb_over_pa {
            if !r.is_finite() || r <= 0.0 {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'known_pb_over_pa' must be finite and > 0",
                ));
            }
        }
        let alpha = get_opt_f64("alpha")?.unwrap_or(0.05);
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "argument 'alpha' must be finite and strictly in (0.0, 1.0)",
            ));
        }
        let cfg = ZzFitConfig {
            eta_mode,
            mc_replicates: mc_reps,
            known_population_ratio_pb_over_pa: known_pb_over_pa,
            homogeneity_alpha: alpha,
            ..Default::default()
        };
        let table_text_opt = get_opt_str("table_text")?;
        let path_opt = get_opt_str("path")?;
        if table_text_opt.is_some() && path_opt.is_some() {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "arguments 'table_text' and 'path' are mutually exclusive",
            ));
        }
        let text = if let Some(inline) = table_text_opt {
            inline.to_string()
        } else if let Some(raw_path) = path_opt {
            let resolved = self
                .policy
                .resolve_sandboxed_path(raw_path)
                .map_err(|e| e.to_tool_error_result())?;
            fs::read_to_string(&resolved).map_err(|e| {
                McpCallToolResult::domain_error("io_error", format!("failed to read table: {e}"))
            })?
        } else {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "provide either 'table_text' (CSV/TSV) or sandboxed 'path'",
            ));
        };
        // X2: Always preserve parser warnings.
        let default_res = get_opt_str("residue")?.unwrap_or("RES1");
        let (datasets, parser_warnings) =
            parse_zz_intensity_table_with_warnings(&text, default_res, seq)
                .map_err(|e| McpCallToolResult::domain_error("parse_error", e))?;
        Ok((datasets, parser_warnings, cfg))
    }

    fn tool_zz_exchange_fit(&self, args: &Map<String, Value>) -> McpCallToolResult {
        use crate::zz_exchange::{
            fit_four_curve, fit_miloushev_composite_ratio, fit_trosy_four_operator,
        };
        const ALLOWED: &[&str] = &[
            "table_text",
            "path",
            "residue",
            "pulse_sequence",
            "model",
            "eta_mode",
            "eta_ratio",
            "eta_ratio_sd",
            "per_state",
            "known_pb_over_pa",
            "mc_replicates",
        ];
        let (datasets, parser_warnings, cfg) = match self.load_zz_exchange_tables(args, ALLOWED) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let model = match args.get("model") {
            None => "two-state".to_string(),
            Some(v) => match v.as_str() {
                Some(s) => s.trim().to_ascii_lowercase(),
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "argument 'model' must be a string",
                    );
                }
            },
        };
        let per_state = match args.get("per_state") {
            None => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "argument 'per_state' must be a boolean",
                    );
                }
            },
        };
        let is_miloushev = matches!(model.as_str(), "miloushev" | "x");
        let is_trosy = matches!(model.as_str(), "trosy-4op" | "trosy" | "4op");
        if !matches!(
            model.as_str(),
            "two-state" | "2state" | "farrow" | "trosy-4op" | "trosy" | "4op" | "miloushev" | "x"
        ) {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "unsupported 'model' (expected two-state|trosy-4op|miloushev)",
            );
        }
        // Y6: Reject silently ignored options.
        if !is_miloushev && args.contains_key("known_pb_over_pa") {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "argument 'known_pb_over_pa' is only valid with model='miloushev'",
            );
        }
        if !is_trosy && per_state {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "argument 'per_state' is only valid with model='trosy-4op'",
            );
        }
        let filtered_datasets: Vec<_> =
            if let Some(res_spec) = args.get("residue").and_then(Value::as_str) {
                if datasets.len() > 1 {
                    let want: Vec<&str> = res_spec
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    let missing: Vec<&str> = want
                        .iter()
                        .copied()
                        .filter(|w| !datasets.iter().any(|d| d.residue == *w))
                        .collect();
                    if !missing.is_empty() {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("residue(s) not found in table: {}", missing.join(", ")),
                        );
                    }
                    datasets
                        .into_iter()
                        .filter(|d| want.contains(&d.residue.as_str()))
                        .collect()
                } else {
                    datasets
                }
            } else {
                datasets
            };
        let mut results = Vec::with_capacity(filtered_datasets.len());
        let mut errors = Vec::new();
        for ds in &filtered_datasets {
            match model.as_str() {
                "two-state" | "2state" | "farrow" => match fit_four_curve(ds, &cfg) {
                    Ok(r) => {
                        let summary = json!({
                            "residue": r.residue,
                            "eta_assumption": r.eta_assumption,
                            "identifiability": r.identifiability,
                            "k_ab": r.k_ab,
                            "k_ba": r.k_ba,
                            "product_rate_s2": r.product_rate_s2,
                            "chi2_red": r.chi2_red,
                            "ci_reliable": r.ci_reliable,
                            "warnings": r.warnings,
                            "result": r,
                        });
                        results.push(summary);
                    }
                    Err(e) => errors.push(json!({ "residue": ds.residue, "error": e })),
                },
                "trosy-4op" | "trosy" | "4op" => {
                    match fit_trosy_four_operator(ds, &cfg, per_state) {
                        Ok(r) => {
                            results.push(json!({
                                "residue": r.residue,
                                "eta_assumption": r.eta_assumption,
                                "identifiability": r.identifiability,
                                "k_ab": r.k_ab,
                                "k_ba": r.k_ba,
                                "product_rate_s2": r.product_rate_s2,
                                "chi2_red": r.chi2_red,
                                "ci_reliable": r.ci_reliable,
                                "warnings": r.warnings,
                                "result": r,
                            }));
                        }
                        Err(e) => errors.push(json!({ "residue": ds.residue, "error": e })),
                    }
                }
                "miloushev" | "x" => {
                    match fit_miloushev_composite_ratio(
                        ds,
                        cfg.known_population_ratio_pb_over_pa,
                        cfg.max_iters,
                    ) {
                        Ok(r) => results.push(json!({
                            "residue": r.residue,
                            "eta_assumption": "composite_ratio(eta cancels identically)",
                            "identifiability": r.identifiability,
                            "product_rate_s2": r.product_rate_s2,
                            "d_at_lower_bound": r.d_at_lower_bound,
                            "d_upper_95_s_inv": r.d_upper_95_s_inv,
                            "effective_d_s_inv": r.effective_d_s_inv,
                            "warnings": r.warnings,
                            "result": r,
                        })),
                        Err(e) => errors.push(json!({ "residue": ds.residue, "error": e })),
                    }
                }
                _ => unreachable!(),
            }
        }
        if results.is_empty() && !errors.is_empty() {
            return McpCallToolResult::domain_error(
                "fit_error",
                format!("all residues failed: {errors:?}"),
            );
        }
        let top_assumption = if is_miloushev {
            "composite_ratio(eta cancels identically)".to_string()
        } else {
            cfg.eta_mode.assumption_label()
        };
        McpCallToolResult::ok_json(&json!({
            "eta_assumption": top_assumption,
            "parser_warnings": parser_warnings,
            "results": results,
            "errors": errors,
        }))
    }

    fn tool_zz_exchange_global(&self, args: &Map<String, Value>) -> McpCallToolResult {
        use crate::zz_exchange::fit_global_shared_rates;
        const ALLOWED: &[&str] = &[
            "table_text",
            "path",
            "residue",
            "pulse_sequence",
            "model",
            "eta_mode",
            "eta_ratio",
            "eta_ratio_sd",
            "mc_replicates",
            "alpha",
        ];
        let (datasets, parser_warnings, cfg) = match self.load_zz_exchange_tables(args, ALLOWED) {
            Ok(v) => v,
            Err(e) => return e,
        };
        if let Some(v) = args.get("model") {
            let Some(s) = v.as_str() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'model' must be a string",
                );
            };
            if !matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "two-state" | "2state" | "farrow"
            ) {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "zz_exchange_global currently supports only model='two-state'",
                );
            }
        }
        let g_datasets: Vec<_> = if let Some(res_spec) = args.get("residue").and_then(Value::as_str)
        {
            let want: Vec<&str> = res_spec
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let missing: Vec<&str> = want
                .iter()
                .copied()
                .filter(|w| !datasets.iter().any(|d| d.residue == *w))
                .collect();
            if !missing.is_empty() {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("residue(s) not found in table: {}", missing.join(", ")),
                );
            }
            let filt: Vec<_> = datasets
                .into_iter()
                .filter(|d| want.contains(&d.residue.as_str()))
                .collect();
            if filt.len() < 2 {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'residue' filter must match at least 2 residues for global fit",
                );
            }
            filt
        } else {
            datasets
        };
        let g = match fit_global_shared_rates(&g_datasets, &cfg) {
            Ok(v) => v,
            Err(e) => return McpCallToolResult::domain_error("fit_error", e),
        };
        McpCallToolResult::ok_json(&json!({
            "eta_assumption": g.eta_assumption,
            "identifiability": g.identifiability,
            "k_ab_global": g.k_ab_global,
            "k_ba_global": g.k_ba_global,
            "product_rate_global": g.product_rate_global,
            "parser_warnings": parser_warnings,
            "homogeneity": g.homogeneity,
            "result": g,
        }))
    }

    fn tool_reaction_fit_kinetics(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let ref_ppm = match Self::parse_optional_finite_f64(args, "ref_ppm") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let ref_conc = match Self::parse_optional_finite_f64(args, "ref_conc") {
            Ok(Some(c)) if c <= 0.0 => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'ref_conc' must be finite and > 0",
                );
            }
            Ok(v) => v,
            Err(e) => return e,
        };
        let model_raw = args
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("auto")
            .trim()
            .to_ascii_lowercase();
        let model_opt = match model_raw.as_str() {
            "auto" => None,
            "zero" => Some(KineticModelKind::ZeroOrder),
            "first" => Some(KineticModelKind::FirstOrder),
            "reversible" => Some(KineticModelKind::ReversibleFirstOrder),
            "consecutive" => Some(KineticModelKind::ConsecutiveFirstOrder),
            "second-homo" => Some(KineticModelKind::SecondOrderHomodimer),
            "second-hetero" => Some(KineticModelKind::SecondOrderHetero),
            "abip" => Some(KineticModelKind::SecondOrderConsecutiveAbip),
            "none" => Some(KineticModelKind::NoReaction),
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported 'model' (expected auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip)",
                );
            }
        };

        let (series, truth, source) = match self.load_sandboxed_reaction_series(args, ref_ppm) {
            Ok(v) => v,
            Err(e) => return e,
        };

        let (rois, ref_name, effective_ref_conc) = if let Some(gt) = &truth {
            let mut list = Vec::with_capacity(gt.species_names.len() + 1);
            for i in 0..gt.species_names.len() {
                let ppm = gt.species_ppm[i];
                list.push(RoiSpec {
                    name: gt.species_names[i].clone(),
                    role: gt.species_roles[i],
                    lo_ppm: ppm - 0.25,
                    hi_ppm: ppm + 0.25,
                    proton_count: 1.0,
                });
            }
            let is_ppm = ref_ppm.unwrap_or(gt.internal_std_ppm);
            list.push(RoiSpec {
                name: "IS".to_string(),
                role: SpeciesRole::InternalStandard,
                lo_ppm: is_ppm - 0.25,
                hi_ppm: is_ppm + 0.25,
                proton_count: 1.0,
            });
            (
                list,
                Some("IS".to_string()),
                Some(ref_conc.unwrap_or(gt.internal_std_conc)),
            )
        } else {
            let mut drift_cfg = DriftDetectionConfig::default();
            if let Some(rp) = ref_ppm {
                drift_cfg.excluded_windows_ppm.push((rp - 0.15, rp + 0.15));
            }
            let drift = match detect_reacting_mixture_drift(&series, &drift_cfg) {
                Ok(d) => d,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "reaction_drift_error",
                        structured_parse_error("reaction_drift_error", &e),
                    );
                }
            };
            let sig: Vec<_> = drift
                .observations
                .iter()
                .filter(|o| o.is_significant)
                .collect();
            let chosen: Vec<_> = if !sig.is_empty() {
                sig
            } else {
                drift.observations.iter().collect()
            };
            if chosen.is_empty() {
                return McpCallToolResult::domain_error(
                    "reaction_fit_error",
                    "no peaks detected in reaction series for kinetic fitting",
                );
            }
            let mut list: Vec<RoiSpec> = chosen
                .into_iter()
                .enumerate()
                .map(|(idx, obs)| RoiSpec {
                    name: format!("P{idx}_{:.2}ppm", obs.center_ppm),
                    role: match obs.suggested_role {
                        SpeciesRole::Unknown => SpeciesRole::Reactant,
                        other => other,
                    },
                    lo_ppm: obs.lo_ppm,
                    hi_ppm: obs.hi_ppm,
                    proton_count: 1.0,
                })
                .collect();
            if let Some(rp) = ref_ppm {
                list.push(RoiSpec {
                    name: "IS".to_string(),
                    role: SpeciesRole::InternalStandard,
                    lo_ppm: rp - 0.15,
                    hi_ppm: rp + 0.15,
                    proton_count: 1.0,
                });
                (list, Some("IS".to_string()), ref_conc.or(Some(1.0)))
            } else {
                (list, None, ref_conc)
            }
        };

        let concentration_unit = if ref_conc.is_some() { "mM" } else { "a.u." };
        // Use the single canonical ROI-integration path identically for both demo and user data
        // (matching CLI and GUI) and report the method explicitly in the output payload.
        let extraction_method = "roi_trapezoid";
        let trajectories = match extract_roi_trajectories(
            &series,
            &rois,
            ref_name.as_deref(),
            effective_ref_conc,
            concentration_unit,
        ) {
            Ok(t) => t,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "reaction_fit_error",
                    structured_parse_error("reaction_fit_error", &e),
                );
            }
        };

        let fit_cfg = KineticFitConfig::default();
        let (best_fit, model_comparison) = if let Some(model) = model_opt {
            let fit = match fit_kinetic_model(&trajectories, model, &fit_cfg) {
                Ok(f) => f,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "reaction_fit_error",
                        structured_parse_error("reaction_fit_error", &e),
                    );
                }
            };
            let comp = vec![ModelComparisonRow {
                model: fit.model,
                num_params: fit.parameters.len(),
                rss: fit.rss,
                rmse: fit.rmse,
                r_squared: fit.r_squared,
                aicc: fit.aicc,
                bic: fit.bic,
                akaike_weight: 1.0,
            }];
            (fit, comp)
        } else {
            let candidates = [
                KineticModelKind::ZeroOrder,
                KineticModelKind::FirstOrder,
                KineticModelKind::ReversibleFirstOrder,
                KineticModelKind::ConsecutiveFirstOrder,
                KineticModelKind::SecondOrderHomodimer,
                KineticModelKind::SecondOrderHetero,
                KineticModelKind::SecondOrderConsecutiveAbip,
                KineticModelKind::NoReaction,
            ];
            match select_best_kinetic_model(&trajectories, &candidates, &fit_cfg) {
                Ok(res) => res,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "reaction_fit_error",
                        structured_parse_error("reaction_fit_error", &e),
                    );
                }
            }
        };

        let stationary_verdict = if best_fit.model == KineticModelKind::NoReaction {
            "no_reaction_stationary"
        } else {
            "reacting"
        };
        McpCallToolResult::ok_json(&json!({
            "source": source,
            "series_label": series.label,
            "model_requested": model_raw,
            "extraction_method": extraction_method,
            "verdict": stationary_verdict,
            "trajectories": trajectories,
            "best_fit": best_fit,
            "model_comparison": model_comparison,
        }))
    }

    fn tool_reaction_mcr_als(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let ref_ppm = match Self::parse_optional_finite_f64(args, "ref_ppm") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let ppm_lo = match Self::parse_optional_finite_f64(args, "ppm_lo") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let ppm_hi = match Self::parse_optional_finite_f64(args, "ppm_hi") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let window_ppm = match (ppm_lo, ppm_hi) {
            (Some(lo), Some(hi)) if lo < hi => Some((lo, hi)),
            (Some(_), Some(_)) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "argument 'ppm_lo' must be strictly less than 'ppm_hi'",
                );
            }
            (Some(_), None) | (None, Some(_)) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "arguments 'ppm_lo' and 'ppm_hi' must both be provided together",
                );
            }
            (None, None) => None,
        };
        let rank_opt = match args.get("rank") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_u64() {
                Some(r) if r >= 1 => Some(r as usize),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "argument 'rank' must be an integer >= 1",
                    );
                }
            },
        };

        let (series, _, source) = match self.load_sandboxed_reaction_series(args, ref_ppm) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let rank = match rank_opt {
            Some(r) => r,
            None => {
                let Some(first) = series.points.first() else {
                    return McpCallToolResult::domain_error(
                        "reaction_mcr_error",
                        "reaction series is empty",
                    );
                };
                let cols: Vec<usize> = match window_ppm {
                    Some((lo, hi)) => (0..first.spectrum.real.len())
                        .filter(|&idx| {
                            let p = first.spectrum.ppm_at(idx);
                            p >= lo && p <= hi
                        })
                        .collect(),
                    None => (0..first.spectrum.real.len()).collect(),
                };
                if cols.is_empty() {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "requested ppm window contains zero spectral bins",
                    );
                }
                let matrix: Vec<Vec<f64>> = series
                    .points
                    .iter()
                    .map(|pt| cols.iter().map(|&c| pt.spectrum.real[c]).collect())
                    .collect();
                match estimate_svd_rank(&matrix) {
                    Ok(est) => {
                        let max_r = matrix.len().min(cols.len()).max(1);
                        est.suggested_rank.clamp(1, max_r)
                    }
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "reaction_mcr_error",
                            structured_parse_error("reaction_mcr_error", &e),
                        );
                    }
                }
            }
        };

        let mcr_cfg = McrAlsConfig {
            rank,
            ..McrAlsConfig::default()
        };
        let result = match run_mcr_als(&series, window_ppm, &mcr_cfg) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "reaction_mcr_error",
                    structured_parse_error("reaction_mcr_error", &e),
                );
            }
        };
        McpCallToolResult::ok_json(&json!({
            "source": source,
            "series_label": series.label,
            "result": result,
        }))
    }

    fn tool_run_metabolomics_chemometrics(&self, args: &Map<String, Value>) -> McpCallToolResult {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'path'",
            );
        };
        let resolved = match self.policy.resolve_sandboxed_path(raw_path) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };

        let samples = match self.load_sandboxed_metabolomics_cohort(&resolved) {
            Ok(s) => s,
            Err(err_res) => return err_res,
        };
        for smp in &samples {
            self.taint(&smp.id);
            self.taint(&smp.group);
            self.taint(&smp.spectrum.name);
            if let Some(ref solv) = smp.spectrum.solvent {
                self.taint(solv);
            }
            for cov in smp.covariates.keys() {
                self.taint(cov);
            }
        }
        if samples.len() < 4 {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!(
                    "metabolomics cohort requires at least 4 samples for PCA/OPLS-DA, got {}",
                    samples.len()
                ),
            );
        }

        let mask_preset = match args
            .get("mask_preset")
            .and_then(Value::as_str)
            .unwrap_or("urine")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "none" => BiofluidMaskPreset::None,
            "aqueous-minimal" | "aqueous" => BiofluidMaskPreset::AqueousMinimal,
            "serum-plasma" | "serum" | "plasma" => BiofluidMaskPreset::SerumPlasma,
            "urine" => BiofluidMaskPreset::Urine,
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported mask_preset (expected 'urine', 'serum-plasma', 'aqueous-minimal', or 'none')",
                );
            }
        };

        let bucketing = match args
            .get("bucketing")
            .and_then(Value::as_str)
            .unwrap_or("adaptive-intelligent")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "adaptive-intelligent" | "aib" | "ai-binning" => BucketingMethod::default(),
            "uniform" => {
                let w = args
                    .get("bin_width_ppm")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v >= 0.002 && *v <= 0.5)
                    .unwrap_or(0.04);
                BucketingMethod::Uniform {
                    bin_width_ppm: w,
                    min_bucket_snr: 0.0,
                }
            }
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported bucketing (expected 'adaptive-intelligent' or 'uniform')",
                );
            }
        };

        let normalization = match args
            .get("normalization")
            .and_then(Value::as_str)
            .unwrap_or("pqn")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "pqn" | "probabilistic-quotient" => NormalizationMethod::ProbabilisticQuotient,
            "tsa" | "total-area" => NormalizationMethod::TotalSpectralArea,
            "internal-standard" | "tsp" | "dss" => NormalizationMethod::InternalStandard {
                target_ppm: 0.0,
                half_window_ppm: 0.08,
            },
            "none" => NormalizationMethod::None,
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported normalization (expected 'pqn', 'tsa', 'internal-standard', or 'none')",
                );
            }
        };

        let scaling = match args
            .get("scaling")
            .and_then(Value::as_str)
            .unwrap_or("pareto")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "pareto" => ScalingMethod::Pareto,
            "uv" | "unit-variance" => ScalingMethod::UnitVariance,
            "mean" | "mean-center" => ScalingMethod::MeanCenter,
            "none" => ScalingMethod::None,
            _ => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported scaling (expected 'pareto', 'uv', 'mean', or 'none')",
                );
            }
        };

        let pca_components = args
            .get("pca_components")
            .and_then(Value::as_u64)
            .unwrap_or(3)
            .clamp(1, 10) as usize;
        let opls_orthogonal_components = args
            .get("opls_orthogonal_components")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .clamp(1, 5) as usize;
        let cv_folds = args
            .get("cv_folds")
            .and_then(Value::as_u64)
            .unwrap_or(5)
            .clamp(2, 10) as usize;
        let n_permutations = args
            .get("permutations")
            .and_then(Value::as_u64)
            .unwrap_or(40)
            .clamp(5, 500) as usize;
        let rng_seed = args
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or(20_261_405);
        let top_k = args
            .get("top_k_biomarkers")
            .and_then(Value::as_u64)
            .unwrap_or(10)
            .clamp(1, 50) as usize;

        let cfg = MetabolomicsPipelineConfig {
            mask_preset,
            bucketing,
            normalization,
            scaling,
            pca_components,
            opls_orthogonal_components,
            cv_folds,
            n_permutations,
            rng_seed,
            ..MetabolomicsPipelineConfig::default()
        };

        let study = run_metabolomics_pipeline(&samples, &cfg);
        let driver_ppm_opt = args
            .get("stocsy_driver_ppm")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .or_else(|| study.biomarkers.first().map(|b| b.center_ppm))
            .or_else(|| study.buckets.first().map(|b| b.center_ppm));

        let stocsy_summary = driver_ppm_opt
            .and_then(|drv| compute_stocsy_at_ppm(drv, &study))
            .map(|st| {
                let mut hits: Vec<Value> = study
                    .buckets
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| {
                        let r2 = st.bucket_r2.get(i).copied().unwrap_or(0.0);
                        (r2 >= 0.50).then(|| {
                            json!({
                                "bucket_index": i,
                                "center_ppm": b.center_ppm,
                                "correlation": st.bucket_correlation.get(i).copied().unwrap_or(0.0),
                                "r2": r2,
                                "covariance": st.bucket_covariance.get(i).copied().unwrap_or(0.0),
                            })
                        })
                    })
                    .collect();
                hits.truncate(20);
                json!({
                    "driver_bucket_index": st.driver_bucket_index,
                    "driver_ppm": st.driver_ppm,
                    "covarying_buckets_r2_ge_0_50": hits,
                    "bmrb_metabolite_matches": st.metabolite_matches.iter().take(5).collect::<Vec<_>>(),
                })
            });

        let top_biomarkers: Vec<_> = study.biomarkers.iter().take(top_k).cloned().collect();

        McpCallToolResult::ok_json(&json!({
            "path": self.policy.relativize_display_path(&resolved),
            "n_samples": study.sample_ids.len(),
            "n_buckets": study.buckets.len(),
            "pca": {
                "explained_variance_ratio": study.pca.explained_variance_ratio,
                "hotelling_t2_limit_95": study.pca.hotelling_t2_limit_95,
                "q_residual_limit_95": study.pca.q_residual_limit_95,
            },
            "opls_da": study.opls_da.as_ref().map(|o| json!({
                "control_group": o.control_group,
                "case_group": o.case_group,
                "r2_x_predictive": o.r2_x_predictive,
                "r2_x_orthogonal": o.r2_x_orthogonal,
                "r2_y": o.r2_y,
                "q2": o.q2,
                "permutation_p_value_q2": o.permutation.p_value_q2,
                "is_validated": o.permutation.is_validated,
            })),
            "top_biomarkers": top_biomarkers,
            "stocsy": stocsy_summary,
        }))
    }

    fn load_sandboxed_metabolomics_cohort(
        &self,
        resolved: &Path,
    ) -> Result<Vec<CohortSample1D>, McpCallToolResult> {
        let cohort_lbl = self.policy.relativize_display_path(resolved);
        let text =
            read_bounded_regular_file_to_string(resolved, &cohort_lbl, MAX_MCP_STRUCTURE_BYTES)?;
        let is_json = resolved
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            || text.trim_start().starts_with('[')
            || text.trim_start().starts_with('{');
        if is_json {
            if let Ok(samples) = serde_json::from_str::<Vec<CohortSample1D>>(&text) {
                return Ok(samples);
            }
            let val: Value = serde_json::from_str(&text).map_err(|e| {
                McpCallToolResult::domain_error(
                    "metabolomics_parse_error",
                    sanitize_serde_json_error("invalid metabolomics cohort JSON", &e),
                )
            })?;
            if let Some(arr) = val.get("samples") {
                let samples: Vec<CohortSample1D> =
                    serde_json::from_value(arr.clone()).map_err(|e| {
                        McpCallToolResult::domain_error(
                            "metabolomics_parse_error",
                            sanitize_serde_json_error("invalid 'samples' array in cohort JSON", &e),
                        )
                    })?;
                return Ok(samples);
            }
            return Err(McpCallToolResult::domain_error(
                "metabolomics_parse_error",
                "JSON cohort file must be an array of CohortSample1D or contain a 'samples' array",
            ));
        }

        // Manifest TSV: `sample_id\tgroup\tpath` — every referenced path MUST pass sandbox resolution!
        let parent_dir = resolved.parent();
        let mut samples = Vec::new();
        for (line_idx, raw_line) in text.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').map(str::trim).collect();
            if line_idx == 0
                && cols.len() >= 3
                && (cols[0].eq_ignore_ascii_case("sample_id") || cols[0].eq_ignore_ascii_case("id"))
            {
                continue;
            }
            if cols.len() < 3 {
                return Err(McpCallToolResult::domain_error(
                    "metabolomics_parse_error",
                    format!(
                        "manifest line {} requires 3 tab-separated columns (sample_id, group, path)",
                        line_idx + 1
                    ),
                ));
            }
            let sample_id = cols[0];
            let group = cols[1];
            let raw_spec_path = cols[2];
            self.taint_path(raw_spec_path);

            // Validate lexical components directly on the manifest entry first so `..` or credential
            // segments inside a manifest are always caught even when joined with `parent_dir`.
            if let Err(sec) = validate_lexical_components(Path::new(raw_spec_path)) {
                return Err(sec.to_tool_error_result());
            }
            let candidate_str = if Path::new(raw_spec_path).is_absolute() {
                raw_spec_path.to_string()
            } else if let Some(pdir) = parent_dir {
                pdir.join(raw_spec_path).to_string_lossy().into_owned()
            } else {
                raw_spec_path.to_string()
            };
            let resolved_spec = match self.policy.resolve_sandboxed_path(&candidate_str) {
                Ok(p) => p,
                Err(sec) => return Err(sec.to_tool_error_result()),
            };
            if !resolved_spec.is_dir() {
                let spec_lbl = self.policy.relativize_display_path(&resolved_spec);
                validate_regular_file_before_read(
                    &resolved_spec,
                    &spec_lbl,
                    MAX_MCP_STRUCTURE_BYTES,
                )?;
            }
            let spec = load_processed_spectrum_1d(&resolved_spec, None).map_err(|e| {
                McpCallToolResult::domain_error(
                    "nmr1d_load_error",
                    format!(
                        "manifest line {}: {}",
                        line_idx + 1,
                        structured_parse_error("nmr1d_load_error", &e)
                    ),
                )
            })?;
            samples.push(CohortSample1D::new(sample_id, group, spec));
        }
        Ok(samples)
    }

    // ========================================================================
    // Phase 21 Read-Only Integrative Structural & AlphaFold MCP Tools (`T21.6b`)
    // ========================================================================

    fn read_sandboxed_shifts_star_or_nef(
        &self,
        raw_path: &str,
    ) -> Result<(PathBuf, Reference), McpCallToolResult> {
        let resolved = self
            .policy
            .resolve_sandboxed_path(raw_path)
            .map_err(|sec| sec.to_tool_error_result())?;
        let rel_lbl = self.policy.relativize_display_path(&resolved);
        let text =
            read_bounded_regular_file_to_string(&resolved, &rel_lbl, MAX_MCP_PHASE21_TEXT_BYTES)?;
        let is_nef = resolved
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("nef"));
        let shifts = if is_nef {
            read_nef_str(&text)
                .and_then(|doc| doc.to_reference())
                .map_err(|e| {
                    McpCallToolResult::domain_error(
                        "nef_parse_error",
                        structured_parse_error("nef_parse_error", &e),
                    )
                })?
        } else {
            read_star_str_all_atoms(&text, None).map_err(|e| {
                McpCallToolResult::domain_error(
                    "nmrstar_parse_error",
                    structured_parse_error("nmrstar_parse_error", &e),
                )
            })?
        };
        self.taint_reference(&shifts);
        Ok((resolved, shifts))
    }

    fn value_contains_uri_scheme(val: &Value, allow_colon_identifier: bool) -> bool {
        match val {
            Value::String(s) => {
                if allow_colon_identifier {
                    s.trim().contains("://")
                } else {
                    has_forbidden_uri_scheme_str(s)
                }
            }
            Value::Array(items) => items
                .iter()
                .any(|item| Self::value_contains_uri_scheme(item, allow_colon_identifier)),
            Value::Object(map) => map
                .iter()
                .any(|(k, v)| Self::key_value_contains_uri_scheme(k, v)),
            _ => false,
        }
    }

    fn key_value_contains_uri_scheme(key: &str, val: &Value) -> bool {
        let allow_colon_id = matches!(
            key,
            "ligand_smiles"
                | "exclude_pdb_ids"
                | "exclude_bmrb_ids"
                | "exclude_uniprot_id"
                | "exclude_family_id"
                | "exclude_topology_id"
        );
        Self::value_contains_uri_scheme(val, allow_colon_id)
    }

    fn reject_network_or_fetch_args(args: &Map<String, Value>) -> Option<McpCallToolResult> {
        for forbidden_key in ["fetch_uniprot", "url", "structure_url", "pae_url"] {
            if args.contains_key(forbidden_key) {
                return Some(McpCallToolResult::domain_error(
                    "network_access_denied",
                    format!(
                        "network fetching ('{forbidden_key}') is strictly disabled in MCP tools; pass workspace-sandboxed local file paths only"
                    ),
                ));
            }
        }
        if args
            .iter()
            .any(|(k, v)| Self::key_value_contains_uri_scheme(k, v))
        {
            return Some(McpCallToolResult::domain_error(
                "network_access_denied",
                "URI schemes (http://, https://, file://, ftp://, data:, etc.) are forbidden in MCP tool arguments; pass workspace-sandboxed local paths only",
            ));
        }
        None
    }

    fn parse_enforced_firewall_seq_identity(
        args: &Map<String, Value>,
    ) -> Result<f64, McpCallToolResult> {
        let requested = args
            .get("max_seq_identity")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_FIREWALL_MAX_SEQ_IDENTITY);
        if !requested.is_finite() || requested <= 0.0 {
            return Err(McpCallToolResult::domain_error(
                "invalid_arguments",
                "max_seq_identity must be a positive finite number in [0.05, 0.25]",
            ));
        }
        if requested > DEFAULT_FIREWALL_MAX_SEQ_IDENTITY + 1e-9 {
            return Err(McpCallToolResult::domain_error(
                "homolog_firewall_violation",
                format!(
                    "requested max_seq_identity ({requested:.3}) exceeds mandatory HomologFirewall ceiling ({DEFAULT_FIREWALL_MAX_SEQ_IDENTITY:.2})"
                ),
            ));
        }
        Ok(requested.clamp(0.05, DEFAULT_FIREWALL_MAX_SEQ_IDENTITY))
    }

    fn parse_string_list_arg(args: &Map<String, Value>, key: &str) -> Vec<String> {
        args.get(key)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn tool_af_concordance(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(raw_struct) = args.get("structure_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'structure_path'",
            );
        };
        let Some(raw_shifts) = args.get("shifts_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'shifts_path'",
            );
        };

        let max_seq_id = match Self::parse_enforced_firewall_seq_identity(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };

        let resolved_struct = match self.policy.resolve_sandboxed_path(raw_struct) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let struct_lbl = self.policy.relativize_display_path(&resolved_struct);
        if let Err(err_res) = validate_regular_file_before_read(
            &resolved_struct,
            &struct_lbl,
            MAX_MCP_STRUCTURE_BYTES,
        ) {
            return err_res;
        }
        let (resolved_shifts, shifts) = match self.read_sandboxed_shifts_star_or_nef(raw_shifts) {
            Ok(pair) => pair,
            Err(err_res) => return err_res,
        };

        let resolved_pae = match args.get("pae_path").and_then(Value::as_str) {
            Some(p) if !p.trim().is_empty() => match self.policy.resolve_sandboxed_path(p) {
                Ok(rp) => {
                    let lbl = self.policy.relativize_display_path(&rp);
                    if let Err(err_res) =
                        validate_regular_file_before_read(&rp, &lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                    {
                        return err_res;
                    }
                    Some(rp)
                }
                Err(sec) => return sec.to_tool_error_result(),
            },
            _ => None,
        };
        let resolved_s2 = match args.get("s2_path").and_then(Value::as_str) {
            Some(p) if !p.trim().is_empty() => match self.policy.resolve_sandboxed_path(p) {
                Ok(rp) => {
                    let lbl = self.policy.relativize_display_path(&rp);
                    if let Err(err_res) =
                        validate_regular_file_before_read(&rp, &lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                    {
                        return err_res;
                    }
                    Some(rp)
                }
                Err(sec) => return sec.to_tool_error_result(),
            },
            _ => None,
        };

        let ingest_opts = AfIngestOptions {
            target_chain_id: args
                .get("chain_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string),
            force_bfactor_plddt: args
                .get("force_bfactor_plddt")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        };
        let af_model = match parse_af_structure_model(&resolved_struct, &ingest_opts) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "structure_parse_error",
                    structured_parse_error("structure_parse_error", &e),
                );
            }
        };

        let pae_opt = match resolved_pae.as_ref() {
            Some(rp) => match parse_pae_json_file(
                rp,
                Some(af_model.chain_id.as_str()),
                Some(af_model.residues.len()),
            ) {
                Ok(pm) => Some(pm),
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "pae_parse_error",
                        structured_parse_error("pae_parse_error", &e),
                    );
                }
            },
            None => None,
        };
        let s2_opt = match resolved_s2.as_ref() {
            Some(rp) => match parse_modelfree_s2_tsv_file(rp) {
                Ok(entries) => Some(entries),
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "s2_parse_error",
                        structured_parse_error("s2_parse_error", &e),
                    );
                }
            },
            None => None,
        };

        let temperature_kelvin = args
            .get("temperature_k")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(298.15);
        let sample_ph = args
            .get("sample_ph")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=14.0).contains(v));

        let conc_cfg = AfConcordanceConfig {
            temperature_kelvin,
            sample_ph,
            exclude_pdb_ids: Self::parse_string_list_arg(args, "exclude_pdb_ids"),
            exclude_bmrb_ids: Self::parse_string_list_arg(args, "exclude_bmrb_ids"),
            exclude_uniprot_id: args
                .get("exclude_uniprot_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            exclude_topology_id: args
                .get("exclude_topology_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            firewall_max_seq_identity: max_seq_id,
        };

        self.taint_serialized(&af_model);
        self.taint_serialized(&s2_opt);
        let report = match evaluate_af_nmr_concordance(
            &af_model,
            &shifts,
            pae_opt.as_ref(),
            s2_opt.as_deref(),
            &conc_cfg,
        ) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "af_concordance_error",
                    structured_parse_error("af_concordance_error", &e),
                );
            }
        };

        let cluster_domains = args
            .get("cluster_pae_domains")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let pae_domains_json = match (&pae_opt, cluster_domains) {
            (Some(pm), true) => {
                match cluster_pae_domains_for_model(&af_model, pm, &PaeClusterConfig::default()) {
                    Ok(part) => Some(json!({
                        "n_domains": part.domains.len(),
                        "n_linkers": part.linkers.len(),
                        "selected_eigengap": part.selected_eigengap,
                        "domains": part.domains,
                        "linkers": part.linkers,
                    })),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "pae_domain_error",
                            structured_parse_error("pae_domain_error", &e),
                        );
                    }
                }
            }
            _ => None,
        };

        McpCallToolResult::ok_json(&json!({
            "structure_path": self.policy.relativize_display_path(&resolved_struct),
            "shifts_path": self.policy.relativize_display_path(&resolved_shifts),
            "pae_path": resolved_pae.as_ref().map(|p| self.policy.relativize_display_path(p)),
            "s2_path": resolved_s2.as_ref().map(|p| self.policy.relativize_display_path(p)),
            "chain_id": report.chain_id,
            "provenance": report.provenance,
            "plddt_source": report.plddt_source,
            "rigidity_source": report.rigidity_source,
            "ingest_diagnostics": report.ingest_diagnostics,
            "summary": report.summary,
            "n_residues": report.residues.len(),
            "class_counts": {
                "concordant_ordered": report.n_concordant_ordered,
                "concordant_disordered": report.n_concordant_disordered,
                "conditional_folding_or_crystal_artifact": report.n_conditional_folding,
                "dynamic_hinge_or_alt_state": report.n_dynamic_hinge_or_alt,
                "unassigned_nmr": report.n_unassigned_nmr,
            },
            "enforced_max_seq_identity": max_seq_id,
            "max_retained_seq_identity": report.max_retained_seq_identity,
            "excluded_templates_count": report.excluded_template_ids.len(),
            "exclusion_list_sha256": report.exclusion_list_sha256,
            "pae_domains": pae_domains_json,
            "residues": report.residues,
        }))
    }

    fn tool_predict_structure_shifts(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(raw_struct) = args.get("structure_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'structure_path'",
            );
        };
        let max_seq_id = match Self::parse_enforced_firewall_seq_identity(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };

        let resolved_struct = match self.policy.resolve_sandboxed_path(raw_struct) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let struct_lbl = self.policy.relativize_display_path(&resolved_struct);
        if let Err(err_res) = validate_regular_file_before_read(
            &resolved_struct,
            &struct_lbl,
            MAX_MCP_STRUCTURE_BYTES,
        ) {
            return err_res;
        }

        let force_bfactor_plddt = args
            .get("force_bfactor_plddt")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let model = match StructureModel::parse_file(&resolved_struct, force_bfactor_plddt) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "structure_parse_error",
                    structured_parse_error("structure_parse_error", &e),
                );
            }
        };

        let sample_ph = args
            .get("sample_ph")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=14.0).contains(v))
            .unwrap_or(6.5);
        let temperature_kelvin = args
            .get("temperature_k")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(298.15);
        let include_methyl_ilvmat = args
            .get("include_methyl_ilvmat")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let query = HomologFirewallQuery {
            query_pdb_ids: Self::parse_string_list_arg(args, "exclude_pdb_ids"),
            query_bmrb_ids: Self::parse_string_list_arg(args, "exclude_bmrb_ids"),
            query_uniprot_id: args
                .get("exclude_uniprot_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_family_id: args
                .get("exclude_family_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_topology_id: args
                .get("exclude_topology_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_ca_coords: None,
        };
        let cfg = StructShiftConfig {
            sample_ph,
            temperature_kelvin,
            include_methyl_ilvmat,
            max_seq_identity: max_seq_id,
            force_bfactor_plddt,
            ..StructShiftConfig::default()
        };

        self.taint_serialized(&model);
        let report = match predict_structure_shifts_with_firewall(&model, &query, &cfg) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "struct_shifts_error",
                    structured_parse_error("struct_shifts_error", &e),
                );
            }
        };

        McpCallToolResult::ok_json(&json!({
            "structure_path": self.policy.relativize_display_path(&resolved_struct),
            "n_residues": report.residues.len(),
            "provenance": report.provenance.as_str(),
            "sample_ph": report.sample_ph,
            "temperature_k": report.temperature_kelvin,
            "include_methyl_ilvmat": report.include_methyl_ilvmat,
            "enforced_max_seq_identity": max_seq_id,
            "max_retained_seq_identity": report.max_retained_seq_identity,
            "retained_template_count": report.retained_template_count,
            "excluded_templates_count": report.excluded_template_ids.len(),
            "exclusion_list_sha256": report.exclusion_list_sha256,
            "corpus_sha256": report.corpus_sha256,
            "residues": report.residues,
        }))
    }

    fn tool_protein_plan_starting_point(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let inline_seq = args.get("sequence").and_then(Value::as_str);
        let fasta_path = args.get("fasta_path").and_then(Value::as_str);
        if inline_seq.is_some() && fasta_path.is_some() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "supply only one of 'sequence' or 'fasta_path', not both",
            );
        }

        let sanitize_protein_label = |raw: &str| -> String {
            let basename = raw
                .trim()
                .rsplit(['/', '\\'])
                .find(|seg| !seg.is_empty())
                .unwrap_or("query_protein");
            sanitize_untrusted_path_label(basename)
        };

        let (derived_name, sequence) = if let Some(raw_fasta) = fasta_path {
            let resolved = match self.policy.resolve_sandboxed_path(raw_fasta) {
                Ok(p) => p,
                Err(sec) => return sec.to_tool_error_result(),
            };
            let disp = self.policy.relativize_display_path(&resolved);
            let text = match read_bounded_regular_file_to_string(
                &resolved,
                &disp,
                MAX_MCP_PHASE21_TEXT_BYTES,
            ) {
                Ok(t) => t,
                Err(err_res) => return err_res,
            };
            let mut hdr_name: Option<String> = None;
            let mut seq = String::new();
            let mut headers = 0usize;
            for line in text.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with(';') {
                    continue;
                }
                if let Some(h) = t.strip_prefix('>') {
                    headers += 1;
                    if headers > 1 {
                        return McpCallToolResult::domain_error(
                            "fasta_parse_error",
                            "multi-entry FASTA is not supported; supply a single protein sequence",
                        );
                    }
                    let tok = h.split_whitespace().next().unwrap_or("").trim();
                    if !tok.is_empty() {
                        hdr_name = Some(sanitize_protein_label(tok));
                    }
                } else {
                    seq.push_str(t);
                    if seq.len() > MAX_MCP_SEQ_CHARS {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("sequence exceeds maximum length ({MAX_MCP_SEQ_CHARS} chars)"),
                        );
                    }
                }
            }
            if seq.is_empty() {
                return McpCallToolResult::domain_error(
                    "fasta_parse_error",
                    "FASTA file contains no amino-acid sequence",
                );
            }
            (hdr_name.unwrap_or_else(|| "query_protein".to_string()), seq)
        } else if let Some(seq) = inline_seq {
            if seq.len() > MAX_MCP_SEQ_CHARS {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("sequence exceeds maximum length ({MAX_MCP_SEQ_CHARS} chars)"),
                );
            }
            ("query_protein".to_string(), seq.to_string())
        } else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required argument 'sequence' or 'fasta_path'",
            );
        };

        let protein_name = args
            .get("protein_name")
            .and_then(Value::as_str)
            .map(sanitize_protein_label)
            .unwrap_or(derived_name);

        let ph = match args.get("ph") {
            None | Some(Value::Null) => 6.5,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && (0.0..=14.0).contains(&x) => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'ph' must be a finite number in [0.0, 14.0]",
                    );
                }
            },
        };
        let temperature_k = match args.get("temp_k") {
            None | Some(Value::Null) => 298.15,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'temp_k' must be a finite number > 0.0",
                    );
                }
            },
        };
        let ionic_strength_m = match args.get("ionic_strength_m") {
            None | Some(Value::Null) => 0.15,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x >= 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'ionic_strength_m' must be a finite number >= 0.0",
                    );
                }
            },
        };
        let field_mhz = match args.get("field_mhz") {
            None | Some(Value::Null) => 600.0,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'field_mhz' must be a finite number > 0.0",
                    );
                }
            },
        };
        let labeling = match args.get("labeling").and_then(Value::as_str) {
            None => PlannerLabeling::Uniform15N13C,
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "uniform" | "uniform15n13c" | "15n13c" | "15n-13c" => {
                    PlannerLabeling::Uniform15N13C
                }
                "perdeuterated" | "perdeuterated2h15n13c" | "2h15n13c" | "2h-15n-13c" => {
                    PlannerLabeling::Perdeuterated2H15N13C
                }
                "methyl-ilvmat" | "methyl_ilvmat" | "methylilvmat13c" | "ilvmat" | "methyl" => {
                    PlannerLabeling::MethylIlvmat13C
                }
                "c13-idp" | "c13_idp" | "c13detectedidp" | "c13" | "idp-13c" | "con" => {
                    PlannerLabeling::C13DetectedIdp
                }
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'labeling' must be uniform, perdeuterated, methyl-ilvmat, or c13-idp",
                    );
                }
            },
        };

        let input = PlannerInput {
            protein_name,
            sequence,
            ph,
            temperature_k,
            ionic_strength_m,
            field_mhz,
            labeling,
            molecular_weight_kda: None,
            plddt: None,
        };
        let plan = match build_starting_point_plan(&input) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "planner_error",
                    structured_parse_error("planner_error", &e),
                );
            }
        };

        McpCallToolResult::ok_json(&json!({
            "protein_name": sanitize_protein_label(&plan.protein_name),
            "residue_count": plan.residue_count,
            "estimated_mw_kda": plan.estimated_mw_kda,
            "proline_fraction": plan.proline_fraction,
            "glycine_fraction": plan.glycine_fraction,
            "regime": plan.regime,
            "crowding_index": plan.crowding_index,
            "virtual_peak_counts": {
                "hsqc": plan.virtual_hsqc.len(),
                "con": plan.virtual_con.len(),
                "methyl": plan.virtual_methyl.len(),
            },
            "anchor_seed_indices": plan.anchor_seed_indices,
            "recommended_experiments": plan.recommended_experiments,
            "diagnostics": plan.diagnostics,
        }))
    }

    fn tool_ensemble_bme_reweight(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let demo = args.get("demo").and_then(Value::as_bool).unwrap_or(false);
        let has_inline = args.get("observables").is_some_and(|v| !v.is_null());
        if demo && has_inline {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "supply either 'demo: true' or inline 'observables', not both",
            );
        }

        let (observables, prior_weights): (Vec<BmeObservable>, Option<Vec<f64>>) = if demo {
            let w_true = [0.72_f64, 0.28_f64];
            let mk =
                |id: &str, kind: BmeObservableKind, p0: f64, p1: f64, sigma: f64| BmeObservable {
                    id: id.to_string(),
                    kind,
                    exp_value: w_true[0] * p0 + w_true[1] * p1,
                    exp_sigma: sigma,
                    conformer_preds: vec![p0, p1],
                };
            (
                vec![
                    mk("CA_12", BmeObservableKind::ChemicalShift, 54.6, 52.1, 0.35),
                    mk("C_12", BmeObservableKind::ChemicalShift, 178.4, 176.2, 0.40),
                    mk("CA_25", BmeObservableKind::ChemicalShift, 58.9, 56.4, 0.35),
                    mk("CB_25", BmeObservableKind::ChemicalShift, 28.4, 30.1, 0.35),
                    mk("PRE_40", BmeObservableKind::Pre, 0.32, 0.86, 0.08),
                    mk("RDC_18", BmeObservableKind::Rdc, 6.2, -1.8, 0.90),
                    mk("3J_HNHA_15", BmeObservableKind::JCoupling3, 4.4, 7.2, 0.45),
                    mk(
                        "Rh",
                        BmeObservableKind::HydrodynamicRadius,
                        18.2,
                        26.8,
                        1.20,
                    ),
                ],
                Some(vec![0.5, 0.5]),
            )
        } else if let Some(obs_val) = args.get("observables") {
            let Some(arr) = obs_val.as_array() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'observables' must be a JSON array",
                );
            };
            if arr.is_empty() || arr.len() > MAX_MCP_BME_OBSERVABLES {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'observables' length must be in 1..={MAX_MCP_BME_OBSERVABLES}"),
                );
            }
            let obs: Vec<BmeObservable> = match serde_json::from_value(obs_val.clone()) {
                Ok(o) => o,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "bme_parse_error",
                        structured_parse_error("bme_parse_error", &e.to_string()),
                    );
                }
            };
            if obs
                .iter()
                .any(|o| o.conformer_preds.len() > MAX_MCP_BME_CONFORMERS)
            {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("conformer_preds length exceeds limit ({MAX_MCP_BME_CONFORMERS})"),
                );
            }
            let prior = match args.get("prior_weights") {
                None | Some(Value::Null) => None,
                Some(pv) => match serde_json::from_value::<Vec<f64>>(pv.clone()) {
                    Ok(w) if w.len() <= MAX_MCP_BME_CONFORMERS => Some(w),
                    Ok(_) => {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!(
                                "prior_weights length exceeds limit ({MAX_MCP_BME_CONFORMERS})"
                            ),
                        );
                    }
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "bme_parse_error",
                            structured_parse_error("bme_parse_error", &e.to_string()),
                        );
                    }
                },
            };
            (obs, prior)
        } else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required argument: pass 'demo: true' or inline 'observables'",
            );
        };

        let theta = match args.get("theta") {
            None | Some(Value::Null) => 1.0,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'theta' must be a finite number > 0.0",
                    );
                }
            },
        };
        let run_lcurve = args.get("lcurve").and_then(Value::as_bool).unwrap_or(false);
        let theta_grid: Option<Vec<f64>> = match args.get("theta_grid") {
            None | Some(Value::Null) => None,
            Some(gv) => match serde_json::from_value::<Vec<f64>>(gv.clone()) {
                Ok(g) if !g.is_empty() && g.len() <= MAX_MCP_BME_THETA_GRID => Some(g),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'theta_grid' must be a non-empty array of <= {MAX_MCP_BME_THETA_GRID} numbers"),
                    );
                }
            },
        };
        let cv_folds: Option<usize> = match args.get("cv_folds") {
            None | Some(Value::Null) => None,
            Some(cv) => match cv.as_u64() {
                Some(k) if (2..=MAX_MCP_BME_OBSERVABLES as u64).contains(&k) => {
                    usize::try_from(k).ok()
                }
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'cv_folds' must be an integer in 2..={MAX_MCP_BME_OBSERVABLES}"),
                    );
                }
            },
        };

        let base_cfg = BmeConfig {
            theta,
            ..BmeConfig::default()
        };
        let lcurve_res = if run_lcurve {
            const DEFAULT_GRID: &[f64] = &[
                0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0,
            ];
            let grid = theta_grid.as_deref().unwrap_or(DEFAULT_GRID);
            match select_bme_theta_lcurve(&observables, prior_weights.as_deref(), grid, &base_cfg) {
                Ok(lc) => Some(lc),
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "bme_error",
                        structured_parse_error("bme_error", &e),
                    );
                }
            }
        } else {
            None
        };

        let fit = if let Some(ref lc) = lcurve_res {
            lc.selected_result.clone()
        } else {
            match run_bme_reweighting(&observables, prior_weights.as_deref(), &base_cfg) {
                Ok(r) => r,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "bme_error",
                        structured_parse_error("bme_error", &e),
                    );
                }
            }
        };

        let cv_res = if let Some(k) = cv_folds {
            let cv_cfg = BmeConfig {
                theta: fit.theta,
                ..base_cfg
            };
            match cross_validate_bme(&observables, prior_weights.as_deref(), k, &cv_cfg) {
                Ok(c) => Some(c),
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "bme_error",
                        structured_parse_error("bme_error", &e),
                    );
                }
            }
        } else {
            None
        };

        let mut payload = json!({
            "theta": fit.theta,
            "chi2_prior": fit.chi2_prior,
            "chi2_reweighted": fit.chi2_reweighted,
            "reduced_chi2_prior": fit.reduced_chi2_prior,
            "reduced_chi2_reweighted": fit.reduced_chi2_reweighted,
            "kl_divergence": fit.kl_divergence,
            "phi_eff": fit.phi_eff,
            "converged": fit.converged,
            "iterations": fit.iterations,
            "weights": fit.weights,
        });
        if let Some(obj) = payload.as_object_mut() {
            if let Some(lc) = lcurve_res {
                obj.insert(
                    "lcurve".to_string(),
                    json!({
                        "selected_theta": lc.selected_theta,
                        "points": lc.points,
                    }),
                );
            }
            if let Some(cv) = cv_res {
                obj.insert("cross_validation".to_string(), json!(cv));
            }
        }
        McpCallToolResult::ok_json(&payload)
    }

    fn tool_predict_protein_coil_shifts(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(sequence) = args.get("sequence").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'sequence'",
            );
        };
        if sequence.len() > MAX_MCP_SEQ_CHARS {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("sequence exceeds maximum length ({MAX_MCP_SEQ_CHARS} chars)"),
            );
        }
        let ph = match args.get("ph") {
            None | Some(Value::Null) => 6.5,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && (0.0..=14.0).contains(&x) => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'ph' must be a finite number in [0.0, 14.0]",
                    );
                }
            },
        };
        let temperature_k = match args.get("temp_k") {
            None | Some(Value::Null) => 298.15,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'temp_k' must be a finite number > 0.0",
                    );
                }
            },
        };
        let ionic_strength_m = match args.get("ionic_strength_m") {
            None | Some(Value::Null) => 0.15,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x >= 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'ionic_strength_m' must be a finite number >= 0.0",
                    );
                }
            },
        };

        let cond = PotenciConditions {
            ph,
            temperature_k,
            ionic_strength_m,
        };
        let rows = match predict_potenci_coil_shifts(sequence, &cond) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "potenci_error",
                    structured_parse_error("potenci_error", &e),
                );
            }
        };
        let residues_json: Vec<Value> = rows
            .into_iter()
            .map(|r| {
                json!({
                    "res_index": r.res_index,
                    "aa": r.aa.to_string(),
                    "hn": r.hn,
                    "n15": r.n15,
                    "ca": r.ca,
                    "cb": r.cb,
                    "c": r.c_prime,
                    "ha": r.ha,
                })
            })
            .collect();

        McpCallToolResult::ok_json(&json!({
            "residue_count": residues_json.len(),
            "conditions": {
                "ph": ph,
                "temperature_k": temperature_k,
                "ionic_strength_m": ionic_strength_m,
            },
            "residues": residues_json,
        }))
    }

    fn tool_elucidate_structure_loop(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let demo = args.get("demo").and_then(Value::as_bool).unwrap_or(false);
        let has_candidates = args.get("candidates").is_some_and(|v| !v.is_null());
        let has_observed = args.get("observed").is_some_and(|v| !v.is_null());
        if demo && (has_candidates || has_observed) {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "supply either 'demo: true' or inline 'candidates'/'observed', not both",
            );
        }

        let solvent = match args.get("solvent") {
            None | Some(Value::Null) => Some("CDCl3".to_string()),
            Some(v) => match v.as_str() {
                Some(s) if !s.trim().is_empty() && s.len() <= 64 => Some(s.trim().to_string()),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'solvent' must be a non-empty string (<= 64 chars)",
                    );
                }
            },
        };
        let mhz = match args.get("mhz") {
            None | Some(Value::Null) => 400.0,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 && x <= 2_000.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'mhz' must be a finite number in (0, 2000]",
                    );
                }
            },
        };
        let beta = match args.get("beta") {
            None | Some(Value::Null) => ScoringConfig::default().beta,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'beta' must be a finite number > 0",
                    );
                }
            },
        };
        let formula = match args.get("formula") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_str() {
                Some(s) if !s.trim().is_empty() && s.len() <= 64 => Some(s.trim().to_string()),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'formula' must be a non-empty string (<= 64 chars)",
                    );
                }
            },
        };
        let exact_mass_da = match args.get("exact_mass_da") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => Some(x),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'exact_mass_da' must be a finite number > 0",
                    );
                }
            },
        };
        let exact_mass_tol_da = match args.get("exact_mass_tol_da") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x >= 0.0 => Some(x),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'exact_mass_tol_da' must be a finite number >= 0",
                    );
                }
            },
        };
        let require_neutral = args
            .get("require_neutral")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let expand_isomers = args
            .get("expand_isomers")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_expanded = match args.get("max_expanded") {
            None | Some(Value::Null) => 64usize,
            Some(v) => match v.as_u64() {
                Some(n) if (1..=256).contains(&n) => n as usize,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'max_expanded' must be an integer in 1..=256",
                    );
                }
            },
        };
        let max_steps = match args.get("max_steps") {
            None | Some(Value::Null) => 1usize,
            Some(v) => match v.as_u64() {
                Some(n) if (1..=2).contains(&n) => n as usize,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'max_steps' must be an integer in 1..=2",
                    );
                }
            },
        };
        let allow_ring_shifts = args
            .get("allow_ring_shifts")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let allow_linker_reversals = args
            .get("allow_linker_reversals")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let allow_fg_swaps = args
            .get("allow_fg_swaps")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let parse_1d = |obj: &Map<String, Value>,
                        key: &str|
         -> Result<Option<Vec<f64>>, McpCallToolResult> {
            let Some(val) = obj.get(key) else {
                return Ok(None);
            };
            if val.is_null() {
                return Ok(None);
            }
            let Some(arr) = val.as_array() else {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'observed.{key}' must be an array of finite numbers"),
                ));
            };
            if arr.len() > MAX_MCP_P35_PEAKS {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'observed.{key}' exceeds maximum length ({MAX_MCP_P35_PEAKS})"),
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_f64() {
                    Some(x) if x.is_finite() => out.push(x),
                    _ => {
                        return Err(McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("'observed.{key}' contains a non-finite or non-numeric shift"),
                        ));
                    }
                }
            }
            Ok(Some(out))
        };

        let mut warnings: Vec<String> = Vec::new();
        for k in args.keys() {
            if !matches!(
                k.as_str(),
                "demo"
                    | "candidates"
                    | "observed"
                    | "acquired_experiments"
                    | "formula"
                    | "solvent"
                    | "mhz"
                    | "exact_mass_da"
                    | "exact_mass_tol_da"
                    | "require_neutral"
                    | "beta"
                    | "expand_isomers"
                    | "max_expanded"
                    | "max_steps"
                    | "allow_ring_shifts"
                    | "allow_linker_reversals"
                    | "allow_fg_swaps"
            ) {
                warnings.push(format!("unknown top-level field '{k}' ignored"));
            }
        }
        let parse_2d = |obj: &Map<String, Value>,
                        key: &str,
                        warnings: &mut Vec<String>|
         -> Result<Option<Vec<ObservedCrossPeak2D>>, McpCallToolResult> {
            let Some(val) = obj.get(key) else {
                return Ok(None);
            };
            if val.is_null() {
                return Ok(None);
            }
            let Some(arr) = val.as_array() else {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'observed.{key}' must be an array of {{f2_ppm, f1_ppm}} objects"),
                ));
            };
            if arr.len() > MAX_MCP_P35_PEAKS {
                return Err(McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'observed.{key}' exceeds maximum length ({MAX_MCP_P35_PEAKS})"),
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let Some(pk_obj) = item.as_object() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'observed.{key}' entries must be {{f2_ppm, f1_ppm}} objects"),
                    ));
                };
                for k in pk_obj.keys() {
                    if !matches!(k.as_str(), "f2_ppm" | "f1_ppm" | "carbon_type") {
                        warnings.push(format!("unknown field 'observed.{key}[{idx}].{k}' ignored"));
                    }
                }
                let f2 = pk_obj.get("f2_ppm").and_then(Value::as_f64);
                let f1 = pk_obj.get("f1_ppm").and_then(Value::as_f64);
                match (f2, f1) {
                    (Some(x), Some(y)) if x.is_finite() && y.is_finite() => {
                        let carbon_type = match pk_obj.get("carbon_type") {
                            None | Some(Value::Null) => None,
                            Some(Value::String(s)) => match CarbonType::parse(s) {
                                Ok(ct) => Some(ct),
                                Err(e) => {
                                    return Err(McpCallToolResult::domain_error(
                                        "invalid_arguments",
                                        format!("'observed.{key}': {e}"),
                                    ));
                                }
                            },
                            Some(_) => {
                                return Err(McpCallToolResult::domain_error(
                                    "invalid_arguments",
                                    format!("'observed.{key}' carbon_type must be a string (C, CH, CH2, CH3)"),
                                ));
                            }
                        };
                        if key == "hsqc" && carbon_type == Some(CarbonType::C) {
                            return Err(McpCallToolResult::domain_error(
                                "invalid_arguments",
                                "'observed.hsqc' carbon_type cannot be quaternary 'C'",
                            ));
                        }
                        out.push(ObservedCrossPeak2D {
                            f2_ppm: x,
                            f1_ppm: y,
                            carbon_type,
                        });
                    }
                    _ => {
                        return Err(McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("'observed.{key}' entries require finite numeric 'f2_ppm' and 'f1_ppm'"),
                        ));
                    }
                }
            }
            Ok(Some(out))
        };

        let parse_h1_peaks =
            |obj: &Map<String, Value>| -> Result<Option<Vec<ObservedH1Peak>>, McpCallToolResult> {
                let Some(val) = obj.get("h1_peaks") else {
                    return Ok(None);
                };
                if val.is_null() {
                    return Ok(None);
                }
                let Some(arr) = val.as_array() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'observed.h1_peaks' must be an array of peak objects",
                    ));
                };
                if arr.len() > MAX_MCP_P35_PEAKS {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'observed.h1_peaks' exceeds maximum length ({MAX_MCP_P35_PEAKS})"),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match serde_json::from_value::<ObservedH1Peak>(item.clone()) {
                        Ok(pk) => out.push(pk),
                        Err(e) => {
                            return Err(McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!("invalid entry in 'observed.h1_peaks': {e}"),
                            ));
                        }
                    }
                }
                Ok(Some(out))
            };

        let parse_c13_peaks =
            |obj: &Map<String, Value>| -> Result<Option<Vec<ObservedC13Peak>>, McpCallToolResult> {
                let Some(val) = obj.get("c13_peaks") else {
                    return Ok(None);
                };
                if val.is_null() {
                    return Ok(None);
                }
                let Some(arr) = val.as_array() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'observed.c13_peaks' must be an array of peak objects",
                    ));
                };
                if arr.len() > MAX_MCP_P35_PEAKS {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!(
                            "'observed.c13_peaks' exceeds maximum length ({MAX_MCP_P35_PEAKS})"
                        ),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match serde_json::from_value::<ObservedC13Peak>(item.clone()) {
                        Ok(pk) => out.push(pk),
                        Err(e) => {
                            return Err(McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!("invalid entry in 'observed.c13_peaks': {e}"),
                            ));
                        }
                    }
                }
                Ok(Some(out))
            };

        let sim_cfg = ForwardSimulationConfig {
            solvent: solvent.clone(),
            ..ForwardSimulationConfig::default()
        };

        let (candidates, mut observed, effective_formula, source, synthetic_demo) = if demo {
            let cands = vec![
                "CCOC(=O)C".to_string(),
                "CCC(=O)OC".to_string(),
                "CCCC(=O)O".to_string(),
                "CC(C)C(=O)O".to_string(),
            ];
            let truth = match validate_candidate_smiles(&cands[0], None) {
                Ok(t) => t,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "elucidation_error",
                        structured_parse_error("elucidation_error", &e.to_string()),
                    );
                }
            };
            let sim = match simulate_candidate_spectra(&truth, &sim_cfg, None) {
                Ok(s) => s,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "elucidation_error",
                        structured_parse_error("elucidation_error", &e.to_string()),
                    );
                }
            };
            let obs = ObservedSpectra {
                h1_ppm: Some(sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
                c13_ppm: Some(sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
                ..ObservedSpectra::default()
            };
            (
                cands,
                obs,
                formula.or_else(|| Some("C4H8O2".to_string())),
                "demo:synthetic-demonstration-c4h8o2-constitutional-isomers",
                true,
            )
        } else {
            let Some(cand_arr) = args.get("candidates").and_then(Value::as_array) else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "missing required argument: pass 'demo: true' or inline 'candidates' array",
                );
            };
            if cand_arr.is_empty() || cand_arr.len() > MAX_MCP_P35_CANDIDATES {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("'candidates' length must be in 1..={MAX_MCP_P35_CANDIDATES}"),
                );
            }
            let mut cands = Vec::with_capacity(cand_arr.len());
            for item in cand_arr {
                let Some(s) = item.as_str() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "each entry in 'candidates' must be a SMILES string",
                    );
                };
                if s.len() > MAX_MCP_P35_SMILES_CHARS {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!(
                            "candidate SMILES exceeds maximum length ({MAX_MCP_P35_SMILES_CHARS} chars)"
                        ),
                    );
                }
                cands.push(s.to_string());
            }

            let obs = match args.get("observed") {
                None | Some(Value::Null) => ObservedSpectra::default(),
                Some(Value::Object(obs_obj)) => {
                    for k in obs_obj.keys() {
                        if !matches!(
                            k.as_str(),
                            "h1_ppm"
                                | "c13_ppm"
                                | "h1_peaks"
                                | "c13_peaks"
                                | "hsqc"
                                | "hmbc"
                                | "cosy"
                                | "noesy"
                                | "roesy"
                        ) {
                            warnings.push(format!("unknown field 'observed.{k}' ignored"));
                        }
                    }
                    let h1_ppm = match parse_1d(obs_obj, "h1_ppm") {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let c13_ppm = match parse_1d(obs_obj, "c13_ppm") {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let h1_peaks = match parse_h1_peaks(obs_obj) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let c13_peaks = match parse_c13_peaks(obs_obj) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let hsqc = match parse_2d(obs_obj, "hsqc", &mut warnings) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let hmbc = match parse_2d(obs_obj, "hmbc", &mut warnings) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let cosy = match parse_2d(obs_obj, "cosy", &mut warnings) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let noesy = match parse_2d(obs_obj, "noesy", &mut warnings) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let roesy = match parse_2d(obs_obj, "roesy", &mut warnings) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    ObservedSpectra {
                        h1_ppm,
                        c13_ppm,
                        h1_peaks,
                        c13_peaks,
                        hsqc,
                        hmbc,
                        cosy,
                        noesy,
                        roesy,
                    }
                }
                Some(_) => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'observed' must be a JSON object when provided",
                    );
                }
            };
            (cands, obs, formula, "inline", false)
        };

        // Mark any additional experiments explicitly listed in `acquired_experiments` as acquired.
        if let Some(acq_val) = args.get("acquired_experiments") {
            if !acq_val.is_null() {
                let Some(acq_arr) = acq_val.as_array() else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'acquired_experiments' must be an array of experiment names",
                    );
                };
                if acq_arr.len() > 16 {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'acquired_experiments' length must be <= 16",
                    );
                }
                for item in acq_arr {
                    let Some(raw) = item.as_str() else {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            "'acquired_experiments' entries must be strings",
                        );
                    };
                    match raw.trim().to_ascii_uppercase().as_str() {
                        "1H" | "H1" => observed.h1_ppm.get_or_insert_with(Vec::new),
                        "13C" | "C13" => observed.c13_ppm.get_or_insert_with(Vec::new),
                        "HSQC" => {
                            let _ = observed.hsqc.get_or_insert_with(Vec::new);
                            continue;
                        }
                        "HMBC" => {
                            let _ = observed.hmbc.get_or_insert_with(Vec::new);
                            continue;
                        }
                        "COSY" => {
                            let _ = observed.cosy.get_or_insert_with(Vec::new);
                            continue;
                        }
                        "NOESY" => {
                            let _ = observed.noesy.get_or_insert_with(Vec::new);
                            continue;
                        }
                        "ROESY" => {
                            let _ = observed.roesy.get_or_insert_with(Vec::new);
                            continue;
                        }
                        other => {
                            return McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!(
                                    "unsupported experiment in 'acquired_experiments': '{other}'"
                                ),
                            );
                        }
                    };
                }
            }
        }

        let validation_spec = if effective_formula.is_some()
            || exact_mass_da.is_some()
            || exact_mass_tol_da.is_some()
            || require_neutral
        {
            Some(CandidateValidationSpec {
                expected_formula: effective_formula.clone(),
                expected_exact_mass_da: exact_mass_da,
                exact_mass_tol_da,
                require_neutral,
            })
        } else {
            None
        };

        let score_cfg = ScoringConfig {
            beta,
            ..ScoringConfig::default()
        };
        let sugg_cfg = SuggestionConfig::default();

        let (session, expansion_json) = if expand_isomers {
            let exp_cfg = IsomerExpansionConfig {
                max_candidates: max_expanded,
                max_depth: max_steps,
                enable_ring_position_shift: allow_ring_shifts,
                enable_cross_ring_swap: true,
                enable_linker_reversal: allow_linker_reversals,
                enable_functional_group_swap: allow_fg_swaps,
                require_neutral,
            };
            match expand_and_rank_regioisomers(
                &candidates,
                &observed,
                validation_spec.as_ref(),
                &exp_cfg,
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            ) {
                Ok((exp_res, sess)) => {
                    let mut prov = Map::new();
                    for c in &exp_res.candidates {
                        prov.insert(
                            c.canonical_smiles.clone(),
                            json!({
                                "move_kind": c.move_kind.as_str(),
                                "parent_smiles": c.parent_smiles,
                                "step": c.depth,
                            }),
                        );
                    }
                    (
                        sess,
                        Some(json!({
                            "generated_count": exp_res.candidates.len(),
                            "rejected_seed_count": exp_res.rejected_seed_count,
                            "truncated": exp_res.truncated,
                            "provenance": prov,
                        })),
                    )
                }
                Err(e) => {
                    let code = match e {
                        crate::chem_analyt::elucidation::ElucidationError::InvalidInput {
                            ..
                        } => "invalid_arguments",
                        _ => "elucidation_error",
                    };
                    return McpCallToolResult::domain_error(
                        code,
                        structured_parse_error(code, &e.to_string()),
                    );
                }
            }
        } else {
            match run_elucidation_loop(
                &candidates,
                &observed,
                validation_spec.as_ref(),
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            ) {
                Ok(s) => (s, None),
                Err(e) => {
                    let code = match e {
                        crate::chem_analyt::elucidation::ElucidationError::InvalidInput {
                            ..
                        } => "invalid_arguments",
                        _ => "elucidation_error",
                    };
                    return McpCallToolResult::domain_error(
                        code,
                        structured_parse_error(code, &e.to_string()),
                    );
                }
            }
        };
        let critique = diagnose_elucidation_residuals(&session);

        let ranked_json: Vec<Value> = session
            .ranked_candidates
            .iter()
            .map(|c| {
                json!({
                    "rank": c.rank,
                    "smiles": c.smiles,
                    "canonical_smiles": c.canonical_smiles,
                    "formula": c.formula,
                    "exact_mass_da": c.exact_mass_da,
                    "rdbe": c.rdbe,
                    "total_cost": c.total_cost,
                    "log_likelihood": c.log_likelihood,
                    "posterior_prob": c.posterior_prob,
                    "h1_mae_ppm": c.h1_mae_ppm,
                    "h1_rmsd_ppm": c.h1_rmsd_ppm,
                    "c13_mae_ppm": c.c13_mae_ppm,
                    "c13_rmsd_ppm": c.c13_rmsd_ppm,
                    "matched_peaks": c.matched_peaks,
                    "missing_peaks": c.missing_peaks,
                    "spurious_peaks": c.spurious_peaks,
                    "experiment_scores": c.experiment_scores,
                    "evidence_breakdown": c.evidence_breakdown,
                })
            })
            .collect();

        let acq_labels: Vec<&'static str> = session
            .acquired_experiments
            .iter()
            .map(ElucidationExperimentKind::as_str)
            .collect();

        let mut out_payload = json!({
            "source": source,
            "synthetic_demo": synthetic_demo,
            "warnings": warnings,
            "verdict": session.verdict.as_str(),
            "none_of_these_fit": session.none_of_these_fit,
            "none_of_these_fit_prob": session.none_of_these_fit_prob,
            "none_of_these_fit_reason": session.none_of_these_fit_reason,
            "probability_scope_note": session.probability_scope_note,
            "critique": critique,
            "formula_constraint": effective_formula,
            "solvent": solvent,
            "mhz": mhz,
            "field_note": "forward shift simulation in ppm is field-independent",
            "acquired_experiments": acq_labels,
            "ranked_candidates": ranked_json,
            "rejected_candidates": session.rejected_candidates,
            "suggestions": session.suggestions,
            "top_candidate_posterior": session.top_candidate_posterior,
            "posterior_entropy_bits": session.posterior_entropy_bits,
            "is_degenerate": session.is_degenerate,
            "summary_note": session.summary_note,
        });
        if let Some(exp_val) = expansion_json {
            out_payload["expansion"] = exp_val;
        }
        McpCallToolResult::ok_json(&out_payload)
    }

    fn tool_predict_heteronucleus_shifts(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(smiles_raw) = args.get("smiles").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'smiles'",
            );
        };
        let smiles = smiles_raw.trim();
        if smiles.is_empty() || smiles.len() > MAX_MCP_P35_SMILES_CHARS {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!(
                    "'smiles' must be a non-empty string (<= {MAX_MCP_P35_SMILES_CHARS} chars)"
                ),
            );
        }
        let nucleus_raw = match args.get("nucleus") {
            None | Some(Value::Null) => "all",
            Some(v) => match v.as_str() {
                Some(s) if !s.trim().is_empty() => s.trim(),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'nucleus' must be one of 19F, 31P, 11B, 29Si, or all",
                    );
                }
            },
        };
        let nucleus_filter = if nucleus_raw.eq_ignore_ascii_case("all") {
            None
        } else {
            match HeteroNucleus::parse(nucleus_raw) {
                Ok(n) => Some(n),
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        structured_parse_error("unsupported_nucleus", &e.to_string()),
                    );
                }
            }
        };

        let solvent = match args.get("solvent") {
            None | Some(Value::Null) => "CDCl3",
            Some(v) => match v.as_str() {
                Some(s) if s.len() <= 64 => s.trim(),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'solvent' must be a non-empty string (<= 64 chars)",
                    );
                }
            },
        };
        let solvent_bucket = match resolve_hetero_solvent(solvent) {
            Ok(b) => b,
            Err(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "unsupported solvent; expected CDCl3, DMSO-d6, CD3OD, D2O, Acetone-d6, C6D6, CD2Cl2, CD3CN, MeCN, THF-d8, Toluene-d8, Pyridine-d5, or Other",
                );
            }
        };
        let predictor_raw = match args.get("predictor") {
            None | Some(Value::Null) => "gnn",
            Some(v) => match v.as_str() {
                Some(s) if !s.trim().is_empty() => s.trim(),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'predictor' must be 'gnn' or 'rule'",
                    );
                }
            },
        };
        let predictor_mode = match HeteroPredictorMode::parse(predictor_raw) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    structured_parse_error("invalid_predictor", &e.to_string()),
                );
            }
        };

        let mol = match AnalytMol::from_smiles(smiles) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "invalid_smiles",
                    structured_parse_error("invalid_smiles", &e),
                );
            }
        };
        let canonical_smiles = mol.to_smiles();
        let predictions = match nucleus_filter {
            Some(nuc) => predict_heteronucleus_shifts_with_mode(
                &mol,
                nuc,
                Some(solvent_bucket),
                predictor_mode,
            ),
            None => predict_all_heteronucleus_shifts_with_mode(
                &mol,
                Some(solvent_bucket),
                predictor_mode,
            ),
        };
        let predictions = match predictions {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "heteronucleus_error",
                    structured_parse_error("heteronucleus_error", &e.to_string()),
                );
            }
        };
        let bundle_cal = predictor_mode == HeteroPredictorMode::Gnn;
        let (calibrated, uncertainty_label) =
            assess_hetero_calibration(&mol, &predictions, bundle_cal);
        let unfamiliar_atoms: Vec<Value> = predictions
            .iter()
            .filter_map(|p| {
                let f = p.familiarity.as_ref()?;
                if f.is_familiar {
                    return None;
                }
                Some(json!({
                    "nucleus": p.nucleus.as_str(),
                    "atom_indices": p.atom_indices,
                    "shift_ppm": p.shift_ppm,
                    "sigma_ppm": p.sigma_ppm,
                    "score": f.score,
                    "support_r1": f.support_r1,
                    "support_r2": f.support_r2,
                    "sigma_multiplier": f.sigma_multiplier,
                    "reason": f.reason.as_deref().unwrap_or("unfamiliar environment"),
                }))
            })
            .collect();
        let has_unfamiliar_atoms = !unfamiliar_atoms.is_empty();
        let insufficient_data = predictions
            .iter()
            .any(|p| p.familiarity.as_ref().is_some_and(|f| f.insufficient_data));
        let uncertainty_warning: Option<String> =
            if !predictions.is_empty() && (has_unfamiliar_atoms || insufficient_data) {
                let (_, rich_warning) =
                    assess_hetero_calibration_with_warning(&mol, &predictions, bundle_cal);
                Some(rich_warning)
            } else {
                None
            };

        McpCallToolResult::ok_json(&json!({
            "smiles": smiles,
            "canonical_smiles": canonical_smiles,
            "predictor": predictor_mode.as_str(),
            "solvent": solvent,
            "solvent_bucket": solvent_bucket,
            "nucleus": nucleus_filter.map_or_else(|| "all".to_string(), |n| n.as_str().to_string()),
            "uncertainty_label": uncertainty_label,
            "uncertainty_calibrated": calibrated,
            "has_unfamiliar_atoms": has_unfamiliar_atoms,
            "insufficient_data": insufficient_data,
            "uncertainty_warning": uncertainty_warning,
            "unfamiliar_atoms": unfamiliar_atoms,
            "prediction_count": predictions.len(),
            "predictions": predictions,
        }))
    }

    fn tool_generate_structures(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        // V6: strictly reject unknown keys before parsing.
        const ALLOWED_KEYS: &[&str] = &[
            "formula",
            "constraints",
            "mode",
            "seed",
            "max_candidates",
            "max_nodes",
            "max_time_ms",
            "max_hmbc_violations",
            "max_cosy_violations",
            "exclude_strained_cages",
        ];
        for key in args.keys() {
            if !ALLOWED_KEYS.contains(&key.as_str()) {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("unknown argument '{key}'"),
                );
            }
        }
        use crate::chem_analyt::structure_gen::{
            generate_structures, parse_molecular_formula, StructureGenConfig,
            StructureGenConstraints,
        };
        use crate::chem_analyt::structure_gen_guided::{
            generate_structures_auto, generate_structures_guided, GuidedSearchConfig,
        };
        let Some(formula_raw) = args.get("formula").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'formula'",
            );
        };
        let formula = match parse_molecular_formula(formula_raw) {
            Ok(f) => f,
            Err(e) => return McpCallToolResult::domain_error("invalid_formula", e.to_string()),
        };
        let constraints = match args.get("constraints") {
            None | Some(Value::Null) => StructureGenConstraints::default(),
            Some(val) if val.is_object() => {
                match serde_json::from_value::<StructureGenConstraints>(val.clone()) {
                    Ok(c) => c,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("invalid 'constraints': {e}"),
                        );
                    }
                }
            }
            Some(_) => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "'constraints' must be a JSON object",
                );
            }
        };
        let mode = match args.get("mode") {
            None | Some(Value::Null) => "auto".to_string(),
            Some(v) => match v.as_str() {
                Some(s) => s.trim().to_ascii_lowercase(),
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'mode' must be a string (auto|exhaustive|guided)",
                    );
                }
            },
        };
        if !matches!(mode.as_str(), "auto" | "exhaustive" | "guided") {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("invalid mode '{mode}' (expected auto|exhaustive|guided)"),
            );
        }
        let parse_u64_arg = |name: &str,
                             min: u64,
                             max: u64,
                             default: Option<u64>|
         -> Result<Option<u64>, McpCallToolResult> {
            match args.get(name) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => {
                    let Some(n) = v.as_u64() else {
                        return Err(McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("'{name}' must be a non-negative integer"),
                        ));
                    };
                    if n < min || n > max {
                        return Err(McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("'{name}' ({n}) must be in {min}..={max}"),
                        ));
                    }
                    Ok(Some(n))
                }
            }
        };
        let max_candidates = match parse_u64_arg(
            "max_candidates",
            1,
            5_000,
            Some(crate::chem_analyt::structure_gen::DEFAULT_INTERACTIVE_MAX_CANDIDATES as u64),
        ) {
            Ok(Some(n)) => n as usize,
            Ok(None) => crate::chem_analyt::structure_gen::DEFAULT_INTERACTIVE_MAX_CANDIDATES,
            Err(e) => return e,
        };
        // V6/U3: shared default node limit across CLI/MCP/GUI (500_000 gives >3x headroom
        // on 10–13 HA molecules) plus 5s wall-clock guard so MCP RPCs return promptly.
        let max_nodes = match parse_u64_arg(
            "max_nodes",
            1,
            2_000_000,
            Some(crate::chem_analyt::structure_gen::DEFAULT_INTERACTIVE_MAX_NODES),
        ) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let max_time_ms = match parse_u64_arg("max_time_ms", 1, 60_000, Some(5_000)) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let seed = match parse_u64_arg("seed", 0, u64::MAX, Some(42)) {
            Ok(Some(n)) => n,
            Ok(None) => 42,
            Err(e) => return e,
        };
        let max_hmbc_violations = match parse_u64_arg("max_hmbc_violations", 0, 64, Some(1)) {
            Ok(Some(n)) => n as usize,
            Ok(None) => 1,
            Err(e) => return e,
        };
        let max_cosy_violations = match parse_u64_arg("max_cosy_violations", 0, 64, Some(0)) {
            Ok(Some(n)) => n as usize,
            Ok(None) => 0,
            Err(e) => return e,
        };
        let exclude_strained_cages = match args.get("exclude_strained_cages") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'exclude_strained_cages' must be a boolean",
                    );
                }
            },
        };

        let cfg = StructureGenConfig {
            seed,
            max_candidates,
            max_nodes,
            max_time_ms,
            max_hmbc_violations,
            max_cosy_violations,
            exclude_strained_cages,
            ..Default::default()
        };
        let gcfg = GuidedSearchConfig::default();
        let outcome = match mode.as_str() {
            "auto" => generate_structures_auto(&formula, &constraints, &cfg, &gcfg),
            "exhaustive" => generate_structures(&formula, &constraints, &cfg).map(|r| (r, false)),
            "guided" => {
                generate_structures_guided(&formula, &constraints, &cfg, &gcfg).map(|r| (r, true))
            }
            other => {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("invalid mode '{other}' (expected auto|exhaustive|guided)"),
                );
            }
        };
        let (result, used_guided_search) = match outcome {
            Ok(pair) => pair,
            Err(e) => return McpCallToolResult::domain_error("generation_failed", e.to_string()),
        };
        let structures: Vec<Value> = result
            .structures
            .iter()
            .map(|s| {
                json!({
                    "smiles": s.smiles,
                    "canonical_key": s.canonical_key,
                    "hmbc_violations": s.hmbc_violations,
                    "cosy_violations": s.cosy_violations,
                    "warnings": s.warnings,
                })
            })
            .collect();
        let truncation_warning: Option<String> = match result.status {
            crate::chem_analyt::structure_gen::SearchStatus::StoppedAtNodeLimit => Some(format!(
                "generation stopped at max_nodes ({} explored); results may be incomplete",
                result.nodes_explored
            )),
            crate::chem_analyt::structure_gen::SearchStatus::StoppedAtTimeLimit => Some(format!(
                "generation stopped at max_time_ms ({:.0} ms); results may be incomplete",
                result.elapsed_ms
            )),
            crate::chem_analyt::structure_gen::SearchStatus::StoppedAtCandidateLimit => {
                Some(format!(
                    "generation stopped at max_candidates ({} returned); additional valid isomers may exist",
                    result.structures.len()
                ))
            }
            _ => None,
        };
        McpCallToolResult::ok_json(&json!({
            "formula": result.formula,
            "mode": mode,
            "used_guided_search": used_guided_search,
            "status": result.status,
            "truncation_warning": truncation_warning,
            "violations_are_upper_bounds": result.violations_are_upper_bounds,
            "nodes_explored": result.nodes_explored,
            "nodes_pruned": result.nodes_pruned,
            "duplicates_rejected": result.duplicates_rejected,
            "elapsed_ms": result.elapsed_ms,
            "warnings": result.warnings,
            "structures": structures,
        }))
    }

    fn tool_generate_3d_conformers(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(smiles_raw) = args.get("smiles").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'smiles'",
            );
        };
        let smiles = smiles_raw.trim();
        if smiles.is_empty() || smiles.len() > MAX_MCP_P35_SMILES_CHARS {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!(
                    "'smiles' must be a non-empty string (<= {MAX_MCP_P35_SMILES_CHARS} chars)"
                ),
            );
        }
        let n_conformers = match args.get("n_conformers") {
            None | Some(Value::Null) => 8usize,
            Some(v) => match v.as_u64() {
                Some(n) if (1..=MAX_CONFORMER_GEN_COUNT as u64).contains(&n) => n as usize,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!(
                            "'n_conformers' must be an integer in 1..={MAX_CONFORMER_GEN_COUNT}"
                        ),
                    );
                }
            },
        };
        let seed = match args.get("seed") {
            None | Some(Value::Null) => 42u64,
            Some(v) => match v.as_u64() {
                Some(s) => s,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'seed' must be a non-negative integer",
                    );
                }
            },
        };
        let temperature_k = match args.get("temperature_k") {
            None | Some(Value::Null) => DEFAULT_TEMPERATURE_K,
            Some(v) => match v.as_f64() {
                Some(t) if t.is_finite() && t > 0.0 => t,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'temperature_k' must be a finite number > 0",
                    );
                }
            },
        };
        let rmsd_threshold_a = match args.get("rmsd_threshold_a") {
            None | Some(Value::Null) => 0.35f64,
            Some(v) => match v.as_f64() {
                Some(r) if r.is_finite() && r >= 0.0 => r,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'rmsd_threshold_a' must be a finite number >= 0",
                    );
                }
            },
        };
        let energy_window_kcal_mol = match args.get("energy_window_kcal_mol") {
            None | Some(Value::Null) => 5.0f64,
            Some(v) => match v.as_f64() {
                Some(e) if e.is_finite() && e > 0.0 => e,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'energy_window_kcal_mol' must be a finite number > 0",
                    );
                }
            },
        };
        let include_sdf = match args.get("include_sdf") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'include_sdf' must be a boolean",
                    );
                }
            },
        };
        let include_xyz = match args.get("include_xyz") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'include_xyz' must be a boolean",
                    );
                }
            },
        };

        let cfg = ConformerGenConfig {
            n_conformers,
            max_attempts: 24usize.max(n_conformers),
            seed,
            rmsd_threshold_a,
            energy_window_kcal_mol,
            temperature_k,
            ..ConformerGenConfig::default()
        };
        let (mol, gen) = match generate_conformers_from_smiles(smiles, &cfg) {
            Ok(pair) => pair,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "conformer_gen_error",
                    structured_parse_error("conformer_gen_error", &e.to_string()),
                );
            }
        };
        let canonical_smiles = mol.to_smiles();
        let energies: Vec<f64> = gen
            .ensemble
            .conformers
            .iter()
            .map(|c| c.energy_kcal_mol)
            .collect();
        let e_min = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let rel_energies: Vec<f64> = energies.iter().map(|&e| (e - e_min).max(0.0)).collect();
        let weights = match compute_boltzmann_weights(&energies, temperature_k) {
            Ok(w) => w,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "conformer_gen_error",
                    structured_parse_error("boltzmann_error", &e.to_string()),
                );
            }
        };
        let sum_sq: f64 = weights.iter().map(|w| w * w).sum();
        let n_eff = if sum_sq > 0.0 && sum_sq.is_finite() {
            1.0 / sum_sq
        } else {
            0.0
        };

        let conformers_json: Vec<Value> = gen
            .ensemble
            .conformers
            .iter()
            .zip(rel_energies.iter())
            .zip(weights.iter())
            .map(|((conf, &rel_e), &w)| {
                let mut entry = json!({
                    "id": conf.id,
                    "energy_kcal_mol": conf.energy_kcal_mol,
                    "rel_energy_kcal_mol": rel_e,
                    "boltzmann_weight": w,
                    "atoms": conf.atoms,
                    "bonds": conf.bonds,
                });
                if let Some(obj) = entry.as_object_mut() {
                    if include_sdf {
                        obj.insert(
                            "sdf_block".to_string(),
                            Value::String(conformer_to_sdf_block(&conf.id, conf)),
                        );
                    }
                    if include_xyz {
                        obj.insert("xyz".to_string(), Value::String(conformer_to_xyz(conf)));
                    }
                }
                entry
            })
            .collect();

        McpCallToolResult::ok_json(&json!({
            "smiles": smiles,
            "canonical_smiles": canonical_smiles,
            "seed": seed,
            "temperature_k": temperature_k,
            "n_conformers": conformers_json.len(),
            "converged_count": gen.converged_count,
            "pruned_duplicates": gen.pruned_duplicates,
            "n_eff": n_eff,
            "energies_kcal_mol": energies,
            "rel_energies_kcal_mol": rel_energies,
            "boltzmann_weights": weights,
            "heavy_to_3d": gen.heavy_to_3d,
            "heavy_attached_h": gen.heavy_attached_h,
            "warnings": gen.warnings,
            "conformers": conformers_json,
        }))
    }

    fn tool_conformer_dp4_score(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(cand_arr) = args.get("candidates").and_then(Value::as_array) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required array argument 'candidates'",
            );
        };
        if cand_arr.is_empty() || cand_arr.len() > MAX_MCP_P35_CANDIDATES {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                format!("'candidates' length must be in 1..={MAX_MCP_P35_CANDIDATES}"),
            );
        }

        let mode = match args.get("mode") {
            None | Some(Value::Null) => Dp4Mode::Dp4,
            Some(v) => match v.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("dp4") => Dp4Mode::Dp4,
                Some("dp4plus") | Some("dp4+") | Some("dp4_plus") => Dp4Mode::Dp4Plus,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'mode' must be 'dp4' or 'dp4plus'",
                    );
                }
            },
        };
        let temp_k = match args.get("temp_k") {
            None | Some(Value::Null) => 298.15,
            Some(v) => match v.as_f64() {
                Some(x) if x.is_finite() && x > 0.0 => x,
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "'temp_k' must be a finite number > 0",
                    );
                }
            },
        };

        let parse_shift_vec =
            |val: Option<&Value>, label: &str| -> Result<Vec<f64>, McpCallToolResult> {
                let Some(v) = val else {
                    return Ok(Vec::new());
                };
                if v.is_null() {
                    return Ok(Vec::new());
                }
                let Some(arr) = v.as_array() else {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'{label}' must be an array of finite numbers"),
                    ));
                };
                if arr.len() > MAX_MCP_P35_SHIFTS {
                    return Err(McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("'{label}' exceeds maximum length ({MAX_MCP_P35_SHIFTS})"),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match item.as_f64() {
                        Some(x) if x.is_finite() => out.push(x),
                        _ => {
                            return Err(McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!("'{label}' contains a non-finite or non-numeric value"),
                            ));
                        }
                    }
                }
                Ok(out)
            };

        let exp_h1 = match parse_shift_vec(args.get("exp_h1"), "exp_h1") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let exp_c13 = match parse_shift_vec(args.get("exp_c13"), "exp_c13") {
            Ok(v) => v,
            Err(e) => return e,
        };
        if exp_h1.is_empty() && exp_c13.is_empty() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "at least one of 'exp_h1' or 'exp_c13' must be non-empty",
            );
        }

        let mut dp4_candidates = Vec::with_capacity(cand_arr.len());
        let mut boltzmann_by_candidate: Vec<Value> = Vec::with_capacity(cand_arr.len());

        for (ci, item) in cand_arr.iter().enumerate() {
            let Some(obj) = item.as_object() else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!("candidates[{ci}] must be a JSON object"),
                );
            };
            let id = match obj.get("id").and_then(Value::as_str) {
                Some(s) if !s.trim().is_empty() && s.len() <= 128 => s.trim().to_string(),
                _ => {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("candidates[{ci}].id must be a non-empty string (<= 128 chars)"),
                    );
                }
            };
            let has_conformers = obj.get("conformers").is_some_and(|v| !v.is_null());
            let has_flat = obj.get("h1_shifts_ppm").is_some_and(|v| !v.is_null())
                || obj.get("c13_shifts_ppm").is_some_and(|v| !v.is_null());
            if has_conformers && has_flat {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    format!(
                        "candidates[{ci}] must provide either 'conformers' or flat 'h1_shifts_ppm'/'c13_shifts_ppm', not both"
                    ),
                );
            }

            if has_conformers {
                let Some(conf_arr) = obj.get("conformers").and_then(Value::as_array) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!("candidates[{ci}].conformers must be an array"),
                    );
                };
                if conf_arr.is_empty() || conf_arr.len() > MAX_MCP_P35_CONFORMERS {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        format!(
                            "candidates[{ci}].conformers length must be in 1..={MAX_MCP_P35_CONFORMERS}"
                        ),
                    );
                }
                let mut energies = Vec::with_capacity(conf_arr.len());
                let mut conf_h1: Vec<Vec<f64>> = Vec::with_capacity(conf_arr.len());
                let mut conf_c13: Vec<Vec<f64>> = Vec::with_capacity(conf_arr.len());
                for (ki, cv) in conf_arr.iter().enumerate() {
                    let Some(cobj) = cv.as_object() else {
                        return McpCallToolResult::domain_error(
                            "invalid_arguments",
                            format!("candidates[{ci}].conformers[{ki}] must be an object"),
                        );
                    };
                    let energy = match cobj.get("energy_kcal_mol").and_then(Value::as_f64) {
                        Some(e) if e.is_finite() => e,
                        _ => {
                            return McpCallToolResult::domain_error(
                                "invalid_arguments",
                                format!(
                                    "candidates[{ci}].conformers[{ki}].energy_kcal_mol must be a finite number"
                                ),
                            );
                        }
                    };
                    let h1 = match parse_shift_vec(
                        cobj.get("h1_shifts_ppm"),
                        &format!("candidates[{ci}].conformers[{ki}].h1_shifts_ppm"),
                    ) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let c13 = match parse_shift_vec(
                        cobj.get("c13_shifts_ppm"),
                        &format!("candidates[{ci}].conformers[{ki}].c13_shifts_ppm"),
                    ) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    if h1.len() != exp_h1.len() {
                        return McpCallToolResult::domain_error(
                            "dp4_mismatch",
                            format!(
                                "candidates[{ci}].conformers[{ki}].h1_shifts_ppm length ({}) != exp_h1 length ({})",
                                h1.len(),
                                exp_h1.len()
                            ),
                        );
                    }
                    if c13.len() != exp_c13.len() {
                        return McpCallToolResult::domain_error(
                            "dp4_mismatch",
                            format!(
                                "candidates[{ci}].conformers[{ki}].c13_shifts_ppm length ({}) != exp_c13 length ({})",
                                c13.len(),
                                exp_c13.len()
                            ),
                        );
                    }
                    energies.push(energy);
                    conf_h1.push(h1);
                    conf_c13.push(c13);
                }
                let weights = match compute_boltzmann_weights(&energies, temp_k) {
                    Ok(w) => w,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "dp4_error",
                            structured_parse_error("dp4_error", &e.to_string()),
                        );
                    }
                };
                let mut avg_h1 = vec![0.0; exp_h1.len()];
                let mut avg_c13 = vec![0.0; exp_c13.len()];
                for (ki, &w) in weights.iter().enumerate() {
                    for (ai, &s) in conf_h1[ki].iter().enumerate() {
                        avg_h1[ai] += w * s;
                    }
                    for (ai, &s) in conf_c13[ki].iter().enumerate() {
                        avg_c13[ai] += w * s;
                    }
                }
                dp4_candidates.push(Dp4Candidate::new(id, avg_h1, avg_c13));
                boltzmann_by_candidate.push(json!(weights));
            } else {
                let h1 = match parse_shift_vec(
                    obj.get("h1_shifts_ppm"),
                    &format!("candidates[{ci}].h1_shifts_ppm"),
                ) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
                let c13 = match parse_shift_vec(
                    obj.get("c13_shifts_ppm"),
                    &format!("candidates[{ci}].c13_shifts_ppm"),
                ) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
                dp4_candidates.push(Dp4Candidate::new(id, h1, c13));
                boltzmann_by_candidate.push(Value::Null);
            }
        }

        let cfg = match mode {
            Dp4Mode::Dp4 => Dp4Config::dp4(),
            Dp4Mode::Dp4Plus => Dp4Config::dp4_plus(),
        };
        let res = match compute_dp4_probabilities(&dp4_candidates, &exp_h1, &exp_c13, &cfg) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "dp4_error",
                    structured_parse_error("dp4_error", &e.to_string()),
                );
            }
        };
        let prob_sum: f64 = res.probabilities.iter().sum();
        let best_id = dp4_candidates[res.best_candidate_index].id.clone();
        let diag_json: Vec<Value> = res
            .candidate_diagnostics
            .iter()
            .zip(boltzmann_by_candidate)
            .map(|(d, bw)| {
                let mut entry = json!({
                    "id": d.id,
                    "h1_stats": d.h1_stats,
                    "c13_stats": d.c13_stats,
                    "total_log_likelihood": d.total_log_likelihood,
                });
                if !bw.is_null() {
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert("boltzmann_weights".to_string(), bw);
                    }
                }
                entry
            })
            .collect();

        McpCallToolResult::ok_json(&json!({
            "mode": match res.mode {
                Dp4Mode::Dp4 => "dp4",
                Dp4Mode::Dp4Plus => "dp4plus",
            },
            "temp_k": temp_k,
            "probabilities": res.probabilities,
            "probability_sum": prob_sum,
            "best_candidate_index": res.best_candidate_index,
            "best_candidate_id": best_id,
            "h1_probabilities": res.h1_probabilities,
            "c13_probabilities": res.c13_probabilities,
            "scaled_probabilities": res.scaled_probabilities,
            "unscaled_probabilities": res.unscaled_probabilities,
            "candidate_diagnostics": diag_json,
        }))
    }

    fn tool_score_cofold_poses(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let max_seq_id = match Self::parse_enforced_firewall_seq_identity(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };
        let Some(raw_poses_arr) = args.get("pose_paths").and_then(Value::as_array) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required non-empty array argument 'pose_paths'",
            );
        };
        if raw_poses_arr.is_empty() {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "'pose_paths' must contain at least 1 candidate complex pose (.cif / .pdb)",
            );
        }
        if raw_poses_arr.len() > MAX_MCP_COFOLD_POSES {
            return McpCallToolResult::domain_error(
                "too_many_poses",
                format!(
                    "'pose_paths' count ({}) exceeds MAX_MCP_COFOLD_POSES ({MAX_MCP_COFOLD_POSES})",
                    raw_poses_arr.len()
                ),
            );
        }

        let mut poses: Vec<StructurePoseInput> = Vec::with_capacity(raw_poses_arr.len());
        let mut pose_display_paths: Vec<String> = Vec::with_capacity(raw_poses_arr.len());
        let mut total_pose_bytes: u64 = 0;
        for item in raw_poses_arr {
            let Some(p) = item.as_str().filter(|s| !s.trim().is_empty()) else {
                return McpCallToolResult::domain_error(
                    "invalid_arguments",
                    "every entry in 'pose_paths' must be a non-empty path string",
                );
            };
            let rp = match self.policy.resolve_sandboxed_path(p) {
                Ok(rp) => rp,
                Err(sec) => return sec.to_tool_error_result(),
            };
            let rel_lbl = self.policy.relativize_display_path(&rp);
            let pose_bytes =
                match validate_regular_file_before_read(&rp, &rel_lbl, MAX_MCP_STRUCTURE_BYTES) {
                    Ok(sz) => sz,
                    Err(err_res) => return err_res,
                };
            total_pose_bytes = total_pose_bytes.saturating_add(pose_bytes);
            if total_pose_bytes > MAX_MCP_COFOLD_TOTAL_BYTES {
                return McpCallToolResult::domain_error(
                    "file_too_large",
                    format!(
                        "cumulative pose_paths size ({total_pose_bytes} bytes) exceeds MAX_MCP_COFOLD_TOTAL_BYTES ({MAX_MCP_COFOLD_TOTAL_BYTES} bytes)"
                    ),
                );
            }
            let mut pose_in = match StructurePoseInput::from_file(&rp) {
                Ok(pi) => pi,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "pose_parse_error",
                        format!(
                            "'{rel_lbl}': {}",
                            structured_parse_error("pose_parse_error", &e.to_string())
                        ),
                    );
                }
            };
            // Scrub host canonical path so MCP outputs remain strictly workspace-relative.
            pose_in.source_path = Some(PathBuf::from(&rel_lbl));
            pose_display_paths.push(rel_lbl);
            poses.push(pose_in);
        }

        let resolve_opt = |key: &str| -> Result<Option<PathBuf>, McpCallToolResult> {
            match args.get(key).and_then(Value::as_str) {
                Some(raw) if !raw.trim().is_empty() => self
                    .policy
                    .resolve_sandboxed_path(raw)
                    .map(Some)
                    .map_err(|sec| sec.to_tool_error_result()),
                _ => Ok(None),
            }
        };

        let apo_path = match resolve_opt("apo_structure_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let restraints_path = match resolve_opt("restraints_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let csp_path = match resolve_opt("csp_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let noe_path = match resolve_opt("noe_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let pre_path = match resolve_opt("pre_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let rdc_path = match resolve_opt("rdc_path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let pcs_path = match resolve_opt("pcs_path") {
            Ok(p) => p,
            Err(e) => return e,
        };

        let mut score_cfg = PoseScoreConfig::default();
        score_cfg.struct_shift_config.max_seq_identity = max_seq_id;
        score_cfg.firewall_query = HomologFirewallQuery {
            query_pdb_ids: Self::parse_string_list_arg(args, "exclude_pdb_ids"),
            query_bmrb_ids: Self::parse_string_list_arg(args, "exclude_bmrb_ids"),
            query_uniprot_id: args
                .get("exclude_uniprot_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_family_id: args
                .get("exclude_family_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_topology_id: args
                .get("exclude_topology_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_ca_coords: None,
        };
        if let Some(frac) = args
            .get("rdc_free_fraction")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=0.5).contains(v))
        {
            score_cfg.rdc_free_fraction = frac;
        }
        if let Some(seed) = args.get("seed").and_then(Value::as_u64) {
            score_cfg.rdc_free_seed = seed;
        }

        let mut raw_input = CofoldRestraintInput {
            receptor_chain_id: args
                .get("receptor_chain_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string),
            binder_chain_id: args
                .get("partner_chain_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string),
            ..CofoldRestraintInput::default()
        };
        let extract_cfg = CofoldRestraintExtractConfig::default();

        if let Some(smi) = args
            .get("ligand_smiles")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let lid = raw_input
                .binder_chain_id
                .clone()
                .unwrap_or_else(|| "L".to_string());
            let (spec, mol) = match ligand_spec_from_octet_str(smi, Some("smi")) {
                Ok(pair) => pair,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "ligand_parse_error",
                        structured_parse_error("ligand_parse_error", &e.to_string()),
                    );
                }
            };
            raw_input.ligand_molecules.insert(lid.clone(), mol);
            raw_input.entities.push(CofoldEntitySpec::Ligand {
                chain_id: lid,
                spec,
            });
        }

        if let Some(ref ap) = apo_path {
            let apo_lbl = self.policy.relativize_display_path(ap);
            let txt =
                match read_bounded_regular_file_to_string(ap, &apo_lbl, MAX_MCP_STRUCTURE_BYTES) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
            let ext = ap
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());
            let model = match StructureModel::parse_str(&txt, ext.as_deref(), false) {
                Ok(m) => m,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "apo_parse_error",
                        structured_parse_error("apo_parse_error", &e),
                    );
                }
            };
            score_cfg.apo_receptor_coord_text = Some(txt);
            score_cfg.apo_receptor_format_hint = ext;
            self.taint_serialized(&model);
            raw_input.apo_receptor_model = Some(model);
        }

        let mut bundle: CofoldRestraintBundle = if let Some(ref sc_p) = restraints_path {
            let sc_lbl = self.policy.relativize_display_path(sc_p);
            let txt = match read_bounded_regular_file_to_string(
                sc_p,
                &sc_lbl,
                MAX_MCP_PHASE21_TEXT_BYTES,
            ) {
                Ok(t) => t,
                Err(err_res) => return err_res,
            };
            match serde_json::from_str(&txt) {
                Ok(b) => b,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "restraints_parse_error",
                        sanitize_serde_json_error("invalid restraints bundle JSON", &e),
                    );
                }
            }
        } else {
            if raw_input.apo_receptor_model.is_none() {
                if let Some(first_pose) = poses.first() {
                    if let Ok(m) = StructureModel::parse_str(
                        &first_pose.coord_text,
                        first_pose.format_hint.as_deref(),
                        false,
                    ) {
                        raw_input.apo_receptor_model = Some(m);
                    }
                }
            }
            if let Some(ref cp) = csp_path {
                let lbl = self.policy.relativize_display_path(cp);
                let txt =
                    match read_bounded_regular_file_to_string(cp, &lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                    {
                        Ok(t) => t,
                        Err(err_res) => return err_res,
                    };
                match parse_csp_restraint_str(&txt) {
                    Ok((rows, kd)) => {
                        raw_input.raw_csp_rows = rows;
                        raw_input.experimental_kd_um = kd;
                    }
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "csp_parse_error",
                            structured_parse_error("csp_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            if let Some(ref np) = noe_path {
                let lbl = self.policy.relativize_display_path(np);
                let txt =
                    match read_bounded_regular_file_to_string(np, &lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                    {
                        Ok(t) => t,
                        Err(err_res) => return err_res,
                    };
                match parse_intermolecular_noe_tsv_str(&txt) {
                    Ok(noes) => raw_input.raw_distance_restraints.extend(noes),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "noe_parse_error",
                            structured_parse_error("noe_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            let default_rec = raw_input
                .receptor_chain_id
                .clone()
                .unwrap_or_else(|| "A".to_string());
            if let Some(ref pp) = pre_path {
                let lbl = self.policy.relativize_display_path(pp);
                let txt =
                    match read_bounded_regular_file_to_string(pp, &lbl, MAX_MCP_PHASE21_TEXT_BYTES)
                    {
                        Ok(t) => t,
                        Err(err_res) => return err_res,
                    };
                match parse_intermolecular_pre_tsv_str(
                    &txt,
                    None,
                    &default_rec,
                    extract_cfg.pre_gamma2_upper_margin_a,
                ) {
                    Ok(pres) => raw_input.raw_distance_restraints.extend(pres),
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "pre_parse_error",
                            structured_parse_error("pre_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            if let Some(ref rdc_p) = rdc_path {
                let lbl = self.policy.relativize_display_path(rdc_p);
                let txt = match read_bounded_regular_file_to_string(
                    rdc_p,
                    &lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match parse_cofold_rdc_tsv_str(&txt, &default_rec) {
                    Ok(m) => raw_input.rdc_media = m,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "rdc_parse_error",
                            structured_parse_error("rdc_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            if let Some(ref pcs_p) = pcs_path {
                let lbl = self.policy.relativize_display_path(pcs_p);
                let txt = match read_bounded_regular_file_to_string(
                    pcs_p,
                    &lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match parse_cofold_pcs_tsv_str(&txt, &default_rec) {
                    Ok(t) => raw_input.pcs_tags = t,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "pcs_parse_error",
                            structured_parse_error("pcs_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            match extract_nmr_interface_restraints(&raw_input, &extract_cfg) {
                Ok(b) => b,
                Err(e) => {
                    return McpCallToolResult::domain_error(
                        "restraints_extract_error",
                        structured_parse_error("restraints_extract_error", &e.to_string()),
                    );
                }
            }
        };

        if restraints_path.is_some() {
            for (k, m) in raw_input.ligand_molecules {
                bundle.ligand_molecules.insert(k, m);
            }
            if let Some(ref rdc_p) = rdc_path {
                let lbl = self.policy.relativize_display_path(rdc_p);
                let txt = match read_bounded_regular_file_to_string(
                    rdc_p,
                    &lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match parse_cofold_rdc_tsv_str(&txt, &bundle.receptor_chain_id) {
                    Ok(m) => bundle.rdc_media = m,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "rdc_parse_error",
                            structured_parse_error("rdc_parse_error", &e.to_string()),
                        );
                    }
                }
            }
            if let Some(ref pcs_p) = pcs_path {
                let lbl = self.policy.relativize_display_path(pcs_p);
                let txt = match read_bounded_regular_file_to_string(
                    pcs_p,
                    &lbl,
                    MAX_MCP_PHASE21_TEXT_BYTES,
                ) {
                    Ok(t) => t,
                    Err(err_res) => return err_res,
                };
                match parse_cofold_pcs_tsv_str(&txt, &bundle.receptor_chain_id) {
                    Ok(t) => bundle.pcs_tags = t,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "pcs_parse_error",
                            structured_parse_error("pcs_parse_error", &e.to_string()),
                        );
                    }
                }
            }
        }

        for pose in &poses {
            self.taint(&pose.pose_id);
            self.taint_serialized(pose);
        }
        self.taint_serialized(&bundle);
        let report = match score_cofold_poses(&poses, &bundle, &score_cfg) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "cofold_score_error",
                    structured_parse_error("cofold_score_error", &e.to_string()),
                );
            }
        };

        let verdict_str = match report.verdict {
            PoseVerdict::RankedConclusive => "RankedConclusive",
            PoseVerdict::InconclusiveOrAllViolated => "InconclusiveOrAllViolated",
        };
        let excl_sha = report
            .poses
            .first()
            .map(|p| p.exclusion_list_sha256.clone())
            .unwrap_or_default();

        McpCallToolResult::ok_json(&json!({
            "pose_paths": pose_display_paths,
            "apo_structure_path": apo_path.as_ref().map(|p| self.policy.relativize_display_path(p)),
            "verdict": verdict_str,
            "top_pose_id": report.top_pose_id,
            "n_poses_evaluated": report.n_poses_evaluated,
            "n_admissible_poses": report.n_admissible_poses,
            "n_surface_csp_hits": report.n_surface_csp_hits,
            "n_distance_restraints": report.n_distance_restraints,
            "n_rdc_media": report.n_rdc_media,
            "n_pcs_tags": report.n_pcs_tags,
            "enforced_max_seq_identity": max_seq_id,
            "exclusion_list_sha256": excl_sha,
            "poses": report.poses,
        }))
    }

    fn tool_classify_excited_state(&self, args: &Map<String, Value>) -> McpCallToolResult {
        if let Some(net_err) = Self::reject_network_or_fetch_args(args) {
            return net_err;
        }
        let Some(raw_struct) = args.get("structure_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'structure_path'",
            );
        };
        let Some(raw_exchange) = args.get("exchange_path").and_then(Value::as_str) else {
            return McpCallToolResult::domain_error(
                "invalid_arguments",
                "missing required string argument 'exchange_path'",
            );
        };
        let max_seq_id = match Self::parse_enforced_firewall_seq_identity(args) {
            Ok(v) => v,
            Err(err_res) => return err_res,
        };

        let shifts_opt = match args.get("shifts_path").and_then(Value::as_str) {
            Some(raw_shifts) if !raw_shifts.trim().is_empty() => {
                match self.read_sandboxed_shifts_star_or_nef(raw_shifts) {
                    Ok(pair) => Some(pair),
                    Err(err_res) => return err_res,
                }
            }
            _ => None,
        };

        let resolved_struct = match self.policy.resolve_sandboxed_path(raw_struct) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let struct_lbl = self.policy.relativize_display_path(&resolved_struct);
        if let Err(err_res) = validate_regular_file_before_read(
            &resolved_struct,
            &struct_lbl,
            MAX_MCP_STRUCTURE_BYTES,
        ) {
            return err_res;
        }
        let resolved_exchange = match self.policy.resolve_sandboxed_path(raw_exchange) {
            Ok(p) => p,
            Err(sec) => return sec.to_tool_error_result(),
        };
        let exch_lbl = self.policy.relativize_display_path(&resolved_exchange);

        let mut alt_conformers: Vec<AltConformerInput> = Vec::new();
        let mut alt_display_paths: Vec<String> = Vec::new();
        if let Some(alt_arr) = args.get("alt_structure_paths").and_then(Value::as_array) {
            if alt_arr.len() > MAX_ALT_STRUCTURES {
                return McpCallToolResult::domain_error(
                    "too_many_alt_structures",
                    format!(
                        "'alt_structure_paths' count ({}) exceeds MAX_ALT_STRUCTURES ({MAX_ALT_STRUCTURES})",
                        alt_arr.len()
                    ),
                );
            }
            let mut total_alt_bytes: u64 = 0;
            for item in alt_arr {
                let Some(p) = item.as_str().filter(|s| !s.trim().is_empty()) else {
                    return McpCallToolResult::domain_error(
                        "invalid_arguments",
                        "every entry in 'alt_structure_paths' must be a non-empty path string",
                    );
                };
                let rp = match self.policy.resolve_sandboxed_path(p) {
                    Ok(rp) => rp,
                    Err(sec) => return sec.to_tool_error_result(),
                };
                let rel_lbl = self.policy.relativize_display_path(&rp);
                let alt_sz =
                    match validate_regular_file_before_read(&rp, &rel_lbl, MAX_MCP_STRUCTURE_BYTES)
                    {
                        Ok(sz) => sz,
                        Err(err_res) => return err_res,
                    };
                total_alt_bytes = total_alt_bytes.saturating_add(alt_sz);
                if total_alt_bytes > MAX_MCP_COFOLD_TOTAL_BYTES {
                    return McpCallToolResult::domain_error(
                        "file_too_large",
                        format!(
                            "cumulative alt_structure_paths size ({total_alt_bytes} bytes) exceeds limit ({MAX_MCP_COFOLD_TOTAL_BYTES} bytes)"
                        ),
                    );
                }
                let alt_model = match StructureModel::parse_file(&rp, false) {
                    Ok(m) => m,
                    Err(e) => {
                        return McpCallToolResult::domain_error(
                            "alt_structure_parse_error",
                            structured_parse_error("alt_structure_parse_error", &e),
                        );
                    }
                };
                alt_display_paths.push(rel_lbl.clone());
                alt_conformers.push(AltConformerInput {
                    label: rel_lbl,
                    model: alt_model,
                });
            }
        }

        let ground_structure = match StructureModel::parse_file(&resolved_struct, false) {
            Ok(m) => m,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "structure_parse_error",
                    structured_parse_error("structure_parse_error", &e),
                );
            }
        };
        let exchange_text = match read_bounded_regular_file_to_string(
            &resolved_exchange,
            &exch_lbl,
            MAX_MCP_PHASE21_TEXT_BYTES,
        ) {
            Ok(t) => t,
            Err(err_res) => return err_res,
        };
        let parsed_exch = match parse_exchange_observations_tsv_with_meta(&exchange_text) {
            Ok(p) => p,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "exchange_parse_error",
                    structured_parse_error("exchange_parse_error", &e),
                );
            }
        };

        let sample_ph = args
            .get("sample_ph")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=14.0).contains(v))
            .unwrap_or(6.5);
        let temperature_kelvin = args
            .get("temperature_k")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(298.15);

        let query = HomologFirewallQuery {
            query_pdb_ids: Self::parse_string_list_arg(args, "exclude_pdb_ids"),
            query_bmrb_ids: Self::parse_string_list_arg(args, "exclude_bmrb_ids"),
            query_uniprot_id: args
                .get("exclude_uniprot_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_family_id: args
                .get("exclude_family_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_topology_id: args
                .get("exclude_topology_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            query_ca_coords: None,
        };
        let cfg = ExcitedStateConfig {
            sample_ph,
            temperature_kelvin,
            max_seq_identity: max_seq_id,
            cpmg_prefiltered_significant_only: parsed_exch.cpmg_prefiltered_significant_only,
            ..ExcitedStateConfig::default()
        };

        self.taint_serialized(&parsed_exch);
        self.taint_serialized(&ground_structure);
        for alt in &alt_conformers {
            self.taint_serialized(&alt.model);
        }
        let ground_shifts_ref = shifts_opt.as_ref().map(|(_, r)| r);
        let report = match classify_excited_state_with_controls(
            ground_shifts_ref,
            &ground_structure,
            &parsed_exch.observations,
            &parsed_exch.control_observations,
            &alt_conformers,
            &query,
            &cfg,
        ) {
            Ok(r) => r,
            Err(e) => {
                return McpCallToolResult::domain_error(
                    "excited_state_error",
                    structured_parse_error("excited_state_error", &e),
                );
            }
        };

        McpCallToolResult::ok_json(&json!({
            "structure_path": struct_lbl,
            "exchange_path": exch_lbl,
            "shifts_path": shifts_opt.as_ref().map(|(p, _)| self.policy.relativize_display_path(p)),
            "alt_structure_paths": alt_display_paths,
            "verdict": report.verdict.as_str(),
            "verdict_detail": report.verdict,
            "abstention_kind": report.abstention_kind,
            "verdict_reason": report.verdict_reason,
            "n_observations": report.n_observations,
            "n_distinct_residues": report.n_distinct_residues,
            "n_distinct_exchanging_residues": report.n_distinct_exchanging_residues,
            "n_signed_observations": report.n_signed_observations,
            "n_unsigned_observations": report.n_unsigned_observations,
            "two_ln_bf_top1_vs_top2": report.two_ln_bf_top1_vs_top2,
            "two_ln_bf_top1_vs_null": report.two_ln_bf_top1_vs_null,
            "two_ln_bf_top1_vs_runnerup_non_null": report.two_ln_bf_top1_vs_runnerup_non_null,
            "runnerup_non_null_hypothesis": report.runnerup_non_null_hypothesis,
            "unmodeled_exchange_two_ln_bf_vs_null": report.unmodeled_exchange_two_ln_bf_vs_null,
            "top1_reduced_chi2": report.top1_reduced_chi2,
            "cpmg_prefiltered_significant_only": report.cpmg_prefiltered_significant_only,
            "error_scale_warning": report.error_scale_warning,
            "chi2_consistency_diagnostic": report.chi2_consistency_diagnostic,
            "warnings": report.warnings,
            "scope_limits_note": report.scope_limits_note,
            "enforced_max_seq_identity": max_seq_id,
            "max_retained_seq_identity": report.ground_max_retained_seq_identity,
            "exclusion_list_sha256": report.ground_exclusion_list_sha256,
            "ranked_hypotheses": report.ranked_hypotheses,
            "warnings": report.warnings,
        }))
    }
}

#[derive(Clone, Debug, Deserialize)]
struct McpDosyPeakJson {
    label: String,
    center_ppm: f64,
    intensities: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize)]
struct McpDosyInputJson {
    #[serde(default)]
    b_values_s_m2: Vec<f64>,
    #[serde(default)]
    gradients_g_per_cm: Vec<f64>,
    #[serde(default)]
    big_delta_s: Option<f64>,
    #[serde(default)]
    little_delta_s: Option<f64>,
    #[serde(default)]
    tau_s: Option<f64>,
    peaks: Vec<McpDosyPeakJson>,
}

impl McpDosyInputJson {
    fn resolve_b_values(&self) -> Result<Vec<f64>, String> {
        if !self.b_values_s_m2.is_empty() {
            return Ok(self.b_values_s_m2.clone());
        }
        if self.gradients_g_per_cm.is_empty() {
            return Err(
                "DOSY JSON requires non-empty 'b_values_s_m2' or 'gradients_g_per_cm'".to_string(),
            );
        }
        let big_delta_s = self
            .big_delta_s
            .ok_or_else(|| "missing 'big_delta_s' when computing b-values".to_string())?;
        let little_delta_s = self
            .little_delta_s
            .ok_or_else(|| "missing 'little_delta_s' when computing b-values".to_string())?;
        compute_b_values_s_m2(
            &self.gradients_g_per_cm,
            DosyNucleus::H1,
            DosySequenceType::Ste,
            GradientShape::Rectangular,
            big_delta_s,
            little_delta_s,
            self.tau_s.unwrap_or(0.0),
        )
        .map_err(|e| format!("{e}"))
    }
}

fn parse_dosy_solvent_arg(raw: &str) -> Result<DosySolvent, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '_'], "")
        .as_str()
    {
        "d2o" => Ok(DosySolvent::D2O),
        "h2o" => Ok(DosySolvent::H2O),
        "cdcl3" => Ok(DosySolvent::CDCl3),
        "dmsod6" | "dmso" => Ok(DosySolvent::DmsoD6),
        "cd3od" | "meod" => Ok(DosySolvent::CD3OD),
        "cd3cn" => Ok(DosySolvent::CD3CN),
        _ => Err(format!(
            "unsupported DOSY solvent '{raw}' (expected D2O, H2O, CDCl3, DMSO-d6, CD3OD, or CD3CN)"
        )),
    }
}

fn parse_dosy_compactness_arg(raw: &str) -> Result<SoluteCompactnessClass, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '_', ' '], "")
        .as_str()
    {
        "smallmolecule" | "small" => Ok(SoluteCompactnessClass::SmallMolecule),
        "globularprotein" | "globular" | "protein" => Ok(SoluteCompactnessClass::GlobularProtein),
        "expandedpolymer" | "polymer" | "idp" => Ok(SoluteCompactnessClass::ExpandedPolymer),
        _ => Err(format!(
            "unsupported compactness_class '{raw}' (expected 'small-molecule', 'globular-protein', or 'expanded-polymer')"
        )),
    }
}

fn parse_assigned_apo_peaks_tsv(text: &str) -> Result<Vec<AssignedAmidePeak>, String> {
    let mut out = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').map(str::trim).collect();
        if line_idx == 0
            && cols.first().is_some_and(|c| {
                c.eq_ignore_ascii_case("seq_id") || c.eq_ignore_ascii_case("residue")
            })
        {
            continue;
        }
        if cols.len() < 4 {
            return Err(format!(
                "apo_peaks_path line {} requires 4 tab columns (seq_id, res_name, h_ppm, n_ppm)",
                line_idx + 1
            ));
        }
        let seq_id: i32 = cols[0]
            .parse()
            .map_err(|_| format!("invalid seq_id '{}' on line {}", cols[0], line_idx + 1))?;
        let res_name = cols[1].to_ascii_uppercase();
        let h_ppm: f64 = cols[2]
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid h_ppm '{}' on line {}", cols[2], line_idx + 1))?;
        let n_ppm: f64 = cols[3]
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid n_ppm '{}' on line {}", cols[3], line_idx + 1))?;
        out.push(AssignedAmidePeak {
            seq_index: out.len(),
            seq_id,
            res_name,
            h_ppm,
            n_ppm,
        });
    }
    Ok(out)
}

/// Top-level synchronous JSON-RPC 2.0 MCP request dispatcher (`T15.1`).
/// Returns `None` for JSON-RPC notifications (`notifications/initialized`) and `Some(json_string)`
/// for all requests or protocol errors.
pub fn handle_mcp_json_request(server: &mut McpServer, raw_json: &str) -> Option<String> {
    server.handle_json_request(raw_json)
}

/// Maximum single HTTP header or request line length (`16 KiB`) read prior to rejection.
pub const MAX_MCP_HEADER_LINE_BYTES: usize = 16 * 1024;
/// Maximum number of HTTP or MIME header lines accepted per request (`128`).
pub const MAX_MCP_HEADER_COUNT: usize = 128;

/// Classification of an HTTP or `stdio` `Content-Length` header value evaluated strictly
/// before any payload buffer allocation (`0` panics, immune to `usize` overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentLengthError {
    Malformed,
    ExceedsLimit { max_bytes: usize },
}

/// Parse a decimal `Content-Length` string digit-by-digit and enforce `<= max_bytes`
/// strictly before allocating any payload buffer, distinguishing malformed/negative values
/// (`Malformed`) from oversized or `usize`-overflowing values (`ExceedsLimit`).
pub fn parse_bounded_content_length(
    raw: &str,
    max_bytes: usize,
) -> Result<usize, ContentLengthError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ContentLengthError::Malformed);
    }
    let mut acc: usize = 0;
    for b in trimmed.bytes() {
        let digit = (b - b'0') as usize;
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or(ContentLengthError::ExceedsLimit { max_bytes })?;
        if acc > max_bytes {
            return Err(ContentLengthError::ExceedsLimit { max_bytes });
        }
    }
    Ok(acc)
}

/// Read at most `max_bytes + 1` bytes up to `\n` so an unterminated or oversized line
/// cannot trigger unbounded memory growth before size validation.
pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    max_bytes: usize,
) -> io::Result<(usize, bool)> {
    buf.clear();
    let cap = (max_bytes as u64).saturating_add(1);
    let n = reader.take(cap).read_line(buf)?;
    let exceeded = buf.len() > max_bytes;
    if exceeded && !buf.ends_with('\n') {
        loop {
            let avail = reader.fill_buf()?;
            if avail.is_empty() {
                break;
            }
            if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
                reader.consume(nl_pos + 1);
                break;
            }
            let take_len = avail.len();
            reader.consume(take_len);
        }
    }
    Ok((n, exceeded))
}

/// Run the MCP `stdio` message loop over any `BufRead` + `Write` pair, transparently supporting
/// both newline-delimited JSON-RPC (`{...}\n`) and `Content-Length: <N>\r\n\r\n{...}` framing
/// with strict pre-allocation frame size enforcement (`MAX_MCP_FRAME_BYTES`).
pub fn run_mcp_stdio_loop<R: BufRead, W: Write>(
    server: &mut McpServer,
    mut reader: R,
    mut writer: W,
) -> io::Result<McpLoopStats> {
    let mut stats = McpLoopStats::default();
    let mut line_buf = String::new();

    loop {
        let (n, exceeded) = read_bounded_line(&mut reader, &mut line_buf, MAX_MCP_FRAME_BYTES)?;
        if n == 0 {
            break; // Clean EOF
        }
        if exceeded {
            let err_resp = JsonRpcResponse::error(
                Value::Null,
                ERR_INVALID_REQUEST,
                format!("stdio line exceeds MAX_MCP_FRAME_BYTES ({MAX_MCP_FRAME_BYTES})"),
                None,
            );
            let out = serde_json::to_string(&err_resp).unwrap_or_default();
            writeln!(writer, "{out}")?;
            writer.flush()?;
            stats.responses_written += 1;
            continue;
        }

        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(len_str) = strip_ascii_prefix_ignore_case(trimmed, "content-length:") {
            let content_len =
                parse_bounded_content_length(len_str, MAX_MCP_FRAME_BYTES).map_err(|err| {
                    let detail = match err {
                        ContentLengthError::Malformed => {
                            format!("invalid Content-Length header '{trimmed}'")
                        }
                        ContentLengthError::ExceedsLimit { max_bytes } => format!(
                            "Content-Length header '{trimmed}' exceeds MAX_MCP_FRAME_BYTES ({max_bytes})"
                        ),
                    };
                    io::Error::new(io::ErrorKind::InvalidData, detail)
                })?;

            // Consume remaining MIME headers up to the blank `\r\n` / `\n` separator line.
            let mut hdr_count = 0usize;
            loop {
                hdr_count += 1;
                if hdr_count > MAX_MCP_HEADER_COUNT {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "too many MIME headers in Content-Length stdio frame",
                    ));
                }
                let mut hdr_line = String::new();
                let (hn, hdr_exceeded) =
                    read_bounded_line(&mut reader, &mut hdr_line, MAX_MCP_HEADER_LINE_BYTES)?;
                if hn == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF before end of Content-Length headers",
                    ));
                }
                if hdr_exceeded {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Content-Length MIME header line exceeds maximum length",
                    ));
                }
                if hdr_line.trim().is_empty() {
                    break;
                }
            }

            let mut payload_bytes = vec![0u8; content_len];
            reader.read_exact(&mut payload_bytes)?;
            stats.frames_read += 1;

            let payload_str = match std::str::from_utf8(&payload_bytes) {
                Ok(s) => s,
                Err(e) => {
                    let err_resp = JsonRpcResponse::error(
                        Value::Null,
                        ERR_PARSE_ERROR,
                        format!("invalid UTF-8 in Content-Length frame: {e}"),
                        None,
                    );
                    let body = serde_json::to_string(&err_resp).unwrap_or_default();
                    write!(writer, "Content-Length: {}\r\n\r\n{body}", body.len())?;
                    writer.flush()?;
                    stats.responses_written += 1;
                    continue;
                }
            };

            if let Some(resp_json) = handle_mcp_json_request(server, payload_str) {
                write!(
                    writer,
                    "Content-Length: {}\r\n\r\n{resp_json}",
                    resp_json.len()
                )?;
                writer.flush()?;
                stats.responses_written += 1;
            } else {
                stats.notifications_handled += 1;
            }
        } else {
            stats.frames_read += 1;
            if let Some(resp_json) = handle_mcp_json_request(server, trimmed) {
                writeln!(writer, "{resp_json}")?;
                writer.flush()?;
                stats.responses_written += 1;
            } else {
                stats.notifications_handled += 1;
            }
        }
    }

    Ok(stats)
}

// ============================================================================
// Constant-Time Bearer Auth & Loopback HTTP Header Guard (`T15.1` / `T15.2`)
// ============================================================================

/// Constant-time byte slice equality check for bearer tokens (`std::hint::black_box` prevents
/// compiler short-circuit optimization).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

fn extract_host_without_port(raw_host: &str) -> &str {
    let trimmed = raw_host.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some((ipv6, _tail)) = rest.split_once(']') {
            return ipv6;
        }
    }
    trimmed.split(':').next().unwrap_or("")
}

/// Validate a `--bind <addr:port>` specification and require a strict loopback IP
/// (`127.0.0.0/8`, `[::1]`, or `localhost:<port>` -> `127.0.0.1:<port>`).
/// Rejects `0.0.0.0`, `[::]`, LAN/WAN IPs, and external hostnames with `PermissionDenied`.
#[cfg(not(target_arch = "wasm32"))]
pub fn parse_loopback_bind_addr(bind: &str) -> io::Result<std::net::SocketAddr> {
    let trimmed = bind.trim();
    if let Some(port_str) = strip_ascii_prefix_ignore_case(trimmed, "localhost:") {
        let port = port_str.trim().parse::<u16>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid port in loopback bind '{trimmed}': {e}"),
            )
        })?;
        return Ok(std::net::SocketAddr::from(([127, 0, 0, 1], port)));
    }
    let addr: std::net::SocketAddr = trimmed.parse().map_err(|e| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "invalid or non-IP bind '{trimmed}' (only loopback IPs such as 127.0.0.1:<port> or [::1]:<port> are permitted): {e}"
            ),
        )
    })?;
    if !addr.ip().is_loopback() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing non-loopback HTTP bind '{addr}': MCP HTTP server must bind exclusively to loopback (127.0.0.1 or [::1])"
            ),
        ));
    }
    Ok(addr)
}

/// Parse an optional `X-Nmr-Access-Mode` HTTP header (`read-only` or `read-write`).
/// Server enforcement applies this header strictly as a monotonic downgrade ceiling (`ReadWrite`
/// -> `ReadOnly` per request; a `ReadOnly` server is never upgraded to `ReadWrite`).
pub fn parse_http_access_mode_header(raw: &str) -> Result<McpAccessMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "read-only" | "readonly" | "ro" => Ok(McpAccessMode::ReadOnly),
        "read-write" | "readwrite" | "rw" => Ok(McpAccessMode::ReadWrite),
        other => Err(format!(
            "unsupported X-Nmr-Access-Mode '{other}' (expected 'read-only' or 'read-write')"
        )),
    }
}

/// Validate HTTP headers for a local loopback MCP endpoint (`127.0.0.1` / `localhost` / `[::1]`
/// `Host`, no cross-origin `Origin`, constant-time `Authorization: Bearer <token>`, and optional
/// `X-Nmr-Access-Mode` ceiling).
/// Returns `Ok(())` or `Err((http_status_code, reason))`.
pub fn validate_loopback_http_headers(
    headers: &BTreeMap<String, String>,
    expected_bearer_token: &str,
) -> Result<(), (u16, String)> {
    // 1. Validate `Host` header against DNS-rebinding attacks.
    let Some(host_val) = headers.get("host") else {
        return Err((403, "missing required Host header".to_string()));
    };
    let host_only = extract_host_without_port(host_val).to_ascii_lowercase();
    if host_only != "127.0.0.1" && host_only != "localhost" && host_only != "::1" {
        return Err((
            403,
            format!("non-loopback Host header '{host_val}' rejected (DNS-rebinding protection)"),
        ));
    }

    // 2. Reject cross-origin browser `Origin` headers (CSRF protection).
    if let Some(origin) = headers.get("origin") {
        let orig_trim = origin.trim().to_ascii_lowercase();
        let is_loopback_origin = orig_trim.starts_with("http://127.0.0.1:")
            || orig_trim == "http://127.0.0.1"
            || orig_trim.starts_with("http://localhost:")
            || orig_trim == "http://localhost"
            || orig_trim.starts_with("http://[::1]:")
            || orig_trim == "http://[::1]";
        if !is_loopback_origin {
            return Err((
                403,
                format!("cross-origin Origin header '{origin}' rejected"),
            ));
        }
    }

    // 3. Constant-time `Authorization: Bearer <token>` verification.
    if expected_bearer_token.trim().is_empty() {
        return Err((500, "empty server bearer token is forbidden".to_string()));
    }
    let Some(auth) = headers.get("authorization") else {
        return Err((401, "missing Authorization: Bearer header".to_string()));
    };
    let Some(provided_token) = strip_ascii_prefix_ignore_case(auth.trim(), "bearer ") else {
        return Err((
            401,
            "Authorization header must use Bearer scheme".to_string(),
        ));
    };
    if !constant_time_eq(
        provided_token.trim().as_bytes(),
        expected_bearer_token.as_bytes(),
    ) {
        return Err((401, "invalid bearer token".to_string()));
    }

    // 4. Validate optional `X-Nmr-Access-Mode` request ceiling header (`20.W1:P3`).
    if let Some(raw_mode) = headers.get("x-nmr-access-mode") {
        if let Err(e) = parse_http_access_mode_header(raw_mode) {
            return Err((400, e));
        }
    }

    Ok(())
}

/// Handle a single synchronous HTTP connection on a loopback `TcpStream` (`T15.1`), capping header
/// and `Content-Length` sizes strictly before any payload buffer allocation (`0` panics).
#[cfg(not(target_arch = "wasm32"))]
pub fn handle_mcp_http_stream(
    server: &mut McpServer,
    mut stream: std::net::TcpStream,
    expected_bearer_token: &str,
) -> io::Result<()> {
    if let Ok(peer) = stream.peer_addr() {
        if !peer.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "rejected non-loopback peer connection",
            ));
        }
    }

    let mut reader = io::BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let (req_bytes, req_exceeded) =
        read_bounded_line(&mut reader, &mut request_line, MAX_MCP_HEADER_LINE_BYTES)?;
    if req_bytes == 0 {
        return Ok(());
    }
    if req_exceeded {
        return write_rejected_http_response(
            &mut reader,
            &mut stream,
            413,
            "Payload Too Large",
            r#"{"error":"request line exceeds maximum length"}"#,
            None,
        );
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_rejected_http_response(
            &mut reader,
            &mut stream,
            400,
            "Bad Request",
            r#"{"error":"bad request"}"#,
            Some(0),
        );
    }
    let method = parts[0];

    let mut headers = BTreeMap::new();
    let mut duplicate_host = false;
    let mut header_count = 0usize;
    loop {
        header_count += 1;
        if header_count > MAX_MCP_HEADER_COUNT {
            return write_rejected_http_response(
                &mut reader,
                &mut stream,
                400,
                "Bad Request",
                r#"{"error":"too many HTTP headers"}"#,
                None,
            );
        }
        let mut line = String::new();
        let (hb, h_exceeded) =
            read_bounded_line(&mut reader, &mut line, MAX_MCP_HEADER_LINE_BYTES)?;
        if hb == 0 || line.trim().is_empty() {
            break;
        }
        if h_exceeded {
            return write_rejected_http_response(
                &mut reader,
                &mut stream,
                413,
                "Payload Too Large",
                r#"{"error":"HTTP header line exceeds maximum length"}"#,
                None,
            );
        }
        if let Some((k, v)) = line.split_once(':') {
            let key_lower = k.trim().to_ascii_lowercase();
            if key_lower == "host" && headers.contains_key("host") {
                duplicate_host = true;
            }
            headers.insert(key_lower, v.trim().to_string());
        }
    }

    let drain_hint = parse_rejected_drain_hint(&headers);

    if duplicate_host {
        return write_rejected_http_response(
            &mut reader,
            &mut stream,
            403,
            "Forbidden",
            r#"{"error":"duplicate Host header rejected"}"#,
            drain_hint,
        );
    }

    if let Err((status, reason)) = validate_loopback_http_headers(&headers, expected_bearer_token) {
        let status_text = match status {
            400 => "Bad Request",
            401 => "Unauthorized",
            500 => "Internal Server Error",
            _ => "Forbidden",
        };
        let body = serde_json::to_string(&json!({ "error": reason })).unwrap_or_default();
        return write_rejected_http_response(
            &mut reader,
            &mut stream,
            status,
            status_text,
            &body,
            drain_hint,
        );
    }

    if method != "POST" {
        return write_rejected_http_response(
            &mut reader,
            &mut stream,
            405,
            "Method Not Allowed",
            r#"{"error":"MCP Streamable HTTP requires POST"}"#,
            drain_hint,
        );
    }

    let content_len = match headers.get("content-length") {
        None => 0usize,
        Some(raw_len) => match parse_bounded_content_length(raw_len, MAX_MCP_FRAME_BYTES) {
            Ok(n) => n,
            Err(ContentLengthError::Malformed) => {
                return write_rejected_http_response(
                    &mut reader,
                    &mut stream,
                    400,
                    "Bad Request",
                    r#"{"error":"invalid Content-Length header"}"#,
                    None,
                );
            }
            Err(ContentLengthError::ExceedsLimit { .. }) => {
                return write_rejected_http_response(
                    &mut reader,
                    &mut stream,
                    413,
                    "Payload Too Large",
                    r#"{"error":"payload exceeds MAX_MCP_FRAME_BYTES"}"#,
                    None,
                );
            }
        },
    };

    let mut body = vec![0u8; content_len];
    reader.read_exact(&mut body)?;
    let body_str = match std::str::from_utf8(&body) {
        Ok(s) => s,
        Err(_) => {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                r#"{"error":"invalid utf8"}"#,
            )?;
            let _ = stream.shutdown(std::net::Shutdown::Write);
            return Ok(());
        }
    };

    let saved_mode = server.policy().access_mode();
    if let Some(Ok(McpAccessMode::ReadOnly)) = headers
        .get("x-nmr-access-mode")
        .map(|raw| parse_http_access_mode_header(raw))
    {
        if saved_mode == McpAccessMode::ReadWrite {
            server.policy_mut().set_access_mode(McpAccessMode::ReadOnly);
        }
    }
    let rpc_resp = handle_mcp_json_request(server, body_str);
    server.policy_mut().set_access_mode(saved_mode);

    match rpc_resp {
        Some(resp_json) => write_http_response(&mut stream, 200, "OK", &resp_json)?,
        None => write_http_response(&mut stream, 202, "Accepted", "")?,
    }
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

/// Bounded stack-only byte budget (`1 MiB`, zero heap allocation) drained on rejected (`400`/`401`/
/// `403`/`405`/`413`) loopback HTTP requests before closing `TcpStream`, preventing BSD/Darwin
/// kernel `TCP RST` (`ECONNRESET`) when split-`send()` HTTP clients transmit headers then body.
#[cfg(not(target_arch = "wasm32"))]
const MAX_MCP_HTTP_REJECT_DRAIN_BYTES: usize = 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
fn parse_rejected_drain_hint(headers: &BTreeMap<String, String>) -> Option<usize> {
    match headers.get("content-length") {
        Some(raw) => parse_bounded_content_length(raw, MAX_MCP_HTTP_REJECT_DRAIN_BYTES).ok(),
        None => {
            if headers.contains_key("transfer-encoding") {
                None
            } else {
                Some(0)
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_rejected_http_body(
    reader: &mut io::BufReader<std::net::TcpStream>,
    expected_bytes: Option<usize>,
    timeout: std::time::Duration,
) -> usize {
    let target = match expected_bytes {
        Some(0) => return 0,
        Some(n) => n.min(MAX_MCP_HTTP_REJECT_DRAIN_BYTES),
        None => MAX_MCP_HTTP_REJECT_DRAIN_BYTES,
    };
    let deadline = std::time::Instant::now() + timeout;
    let mut drained = 0usize;
    let mut scratch = [0u8; 8192];
    while drained < target {
        let now = std::time::Instant::now();
        if now >= deadline {
            break;
        }
        let rem_time = (deadline - now).max(std::time::Duration::from_millis(1));
        let _ = reader.get_ref().set_read_timeout(Some(rem_time));
        let want = (target - drained).min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => break,
            Ok(n) => drained += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    drained
}

#[cfg(not(target_arch = "wasm32"))]
fn write_rejected_http_response(
    reader: &mut io::BufReader<std::net::TcpStream>,
    stream: &mut std::net::TcpStream,
    status_code: u16,
    status_text: &str,
    body: &str,
    expected_body_bytes: Option<usize>,
) -> io::Result<()> {
    let pre_drained = drain_rejected_http_body(
        reader,
        expected_body_bytes,
        std::time::Duration::from_millis(200),
    );
    write_http_response(stream, status_code, status_text, body)?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let post_budget = match expected_body_bytes {
        Some(n) => n
            .min(MAX_MCP_HTTP_REJECT_DRAIN_BYTES)
            .saturating_sub(pre_drained),
        None => MAX_MCP_HTTP_REJECT_DRAIN_BYTES,
    };
    if post_budget > 0 {
        let _ = drain_rejected_http_body(
            reader,
            Some(post_budget),
            std::time::Duration::from_millis(50),
        );
    }
    Ok(())
}

/// Bind a synchronous loopback MCP Streamable HTTP server on `bind_spec` (`127.0.0.1:<port>` or
/// `[::1]:<port>`), enforcing non-empty bearer-token authentication and optionally stopping after
/// `max_requests` connections (for deterministic CLI/integration tests).
#[cfg(not(target_arch = "wasm32"))]
pub fn run_mcp_http_server(
    server: &mut McpServer,
    bind_spec: &str,
    expected_bearer_token: &str,
    max_requests: Option<usize>,
) -> io::Result<std::net::SocketAddr> {
    if expected_bearer_token.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "MCP HTTP transport requires a non-empty --token <bearer>",
        ));
    }
    let bind_addr = parse_loopback_bind_addr(bind_spec)?;
    let listener = std::net::TcpListener::bind(bind_addr)?;
    let local_addr = listener.local_addr()?;

    let mut served = 0usize;
    if max_requests == Some(0) {
        return Ok(local_addr);
    }
    for stream in listener.incoming().flatten() {
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(10)));
        let _ = handle_mcp_http_stream(server, stream, expected_bearer_token);
        served += 1;
        if let Some(limit) = max_requests {
            if served >= limit {
                break;
            }
        }
    }
    Ok(local_addr)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_http_response(
    stream: &mut std::net::TcpStream,
    status_code: u16,
    status_text: &str,
    body: &str,
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status_code} {status_text}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

// ============================================================================
// Guided Spectroscopist Prompts (`T15.3`)
// ============================================================================

fn builtin_prompt_descriptors() -> Vec<McpPromptDescriptor> {
    vec![
        McpPromptDescriptor {
            name: "triage-qc".to_string(),
            description: "Multi-step dataset quality-control triage over unlabelled referencing, 3D aliphatic support, sequential connectivity, and calibrated confidence caps.".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory or relative dataset folder.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "peaks_path".to_string(),
                    description: "Relative path to the picked or curated peak list TSV.".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "sequence_or_star_path".to_string(),
                    description: "Relative path to the sequence FASTA or NMR-STAR file.".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "solver".to_string(),
                    description: "Backbone solver engine ('evo-graph', 'standard', or 'bayes-sa').".to_string(),
                    required: false,
                },
            ],
        },
        McpPromptDescriptor {
            name: "resolve-ambiguous-strips".to_string(),
            description: "Guided sequential (i, i-1) 3D strip disambiguation for crowded amide roots, pre-Proline shifts, and degenerate Gly/Ser/Thr/Ala spin systems.".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory containing spectra or peak lists.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "ambiguous_residues".to_string(),
                    description: "Comma-separated residue numbers or sequence stretch requiring strip disambiguation.".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "experiments".to_string(),
                    description: "Available 2D/3D experiments (e.g. 'HSQC,HNCACB,CBCACONH,HNCO,HNCACO').".to_string(),
                    required: false,
                },
            ],
        },
        McpPromptDescriptor {
            name: "deconvolve-1d-mixture-dosy".to_string(),
            description: "Analytical 1D NMR multiplet deconvolution, Fulmer-2010 solvent referencing, qNMR molar purity, and BIC-selected discrete Stejskal-Tanner DOSY mixture analysis.".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory containing 1D and/or pseudo-2D diffusion data.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "solvent".to_string(),
                    description: "Deuterated solvent ('D2O', 'CDCl3', 'DMSO-d6', or 'CD3OD').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "fit_mode".to_string(),
                    description: "Diffusion fitting mode ('discrete-bic' default vs opt-in 'contin-ilt').".to_string(),
                    required: false,
                },
            ],
        },
        McpPromptDescriptor {
            name: "fit-cest-cpmg-exchange".to_string(),
            description: "Guided invisible-state chemical exchange workflow for 2-/3-state Bloch-McConnell CEST and multi-field Baldwin-2014 CPMG relaxation dispersion.".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory containing pseudo-3D CEST or CPMG plane series.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "experiment_type".to_string(),
                    description: "Exchange experiment family ('CEST', 'DEST', 'CPMG', or 'R1rho').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "field_mhz".to_string(),
                    description: "Static spectrometer 1H field strengths in MHz (e.g. '600,800').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "states".to_string(),
                    description: "Number of kinetic exchange states ('2' or '3').".to_string(),
                    required: false,
                },
            ],
        },
        McpPromptDescriptor {
            name: "analyze-metabolomics-cohort".to_string(),
            description: "Guided untargeted 1D NMR biofluid metabolomics workflow covering solvent/urea masking, AI-Binning, PQN normalization, PCA outlier screening, leak-free OPLS-DA permutation validation, and STOCSY BMRB matching.".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory containing cohort JSON/TSV manifest and 1D spectra.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "cohort_path".to_string(),
                    description: "Relative path to the cohort JSON or manifest TSV (default: 'cohort.json').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "biofluid".to_string(),
                    description: "Biofluid exclusion mask preset ('urine', 'serum-plasma', or 'aqueous-minimal').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "driver_ppm".to_string(),
                    description: "Optional 1H chemical shift in ppm for STOCSY spin-system structural correlation.".to_string(),
                    required: false,
                },
            ],
        },
        McpPromptDescriptor {
            name: "validate-and-dock-alphafold-model".to_string(),
            description: "Guided read-only integrative structural NMR workflow validating an AlphaFold .cif + PAE JSON model against solution NMR rigidity (RCI-S^2 / Lipari-Szabo S^2), partitioning spectral PAE rigid domains, predicting HomologFirewall 3D shifts, and re-scoring pre-computed candidate poses under 20% ByPeptidePlane RdcFree holdout (no rigid-body docking is performed in MCP).".to_string(),
            arguments: vec![
                McpPromptArgument {
                    name: "workspace_path".to_string(),
                    description: "Workspace directory containing coordinates, PAE JSON, and NMR restraint bundles.".to_string(),
                    required: true,
                },
                McpPromptArgument {
                    name: "structure_path".to_string(),
                    description: "Relative path to the AlphaFold or 3D structure .cif / .pdb file (default: 'model.cif').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "pae_path".to_string(),
                    description: "Relative path to the N x N PAE JSON file (default: 'pae.json').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "shifts_path".to_string(),
                    description: "Relative path to the assigned NMR-STAR (.str) or NEF (.nef) shift file (default: 'assigned.str').".to_string(),
                    required: false,
                },
                McpPromptArgument {
                    name: "restraints_path".to_string(),
                    description: "Optional relative path to a <prefix>.nmr_restraints.json interface restraint bundle for score_cofold_poses (default: '.nmr_restraints.json').".to_string(),
                    required: false,
                },
            ],
        },
    ]
}

fn build_spectroscopist_prompt(
    name: &str,
    args: &Map<String, Value>,
) -> Result<McpGetPromptResult, JsonRpcError> {
    let get_opt = |k: &str, default: &str| -> String {
        args.get(k)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default)
            .to_string()
    };
    let require_workspace = || -> Result<String, JsonRpcError> {
        args.get("workspace_path")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| JsonRpcError {
                code: ERR_INVALID_PARAMS,
                message: format!("prompt '{name}' requires non-empty argument 'workspace_path'"),
                data: None,
            })
    };

    match name {
        "triage-qc" => {
            let ws = require_workspace()?;
            let peaks = get_opt("peaks_path", "peaks.tsv");
            let seq = get_opt("sequence_or_star_path", "sequence.fasta");
            let solver = get_opt("solver", "evo-graph");
            Ok(McpGetPromptResult {
                description: format!("Dataset QC triage workflow for '{ws}' (solver: {solver})"),
                messages: vec![
                    McpPromptMessage {
                        role: "user".to_string(),
                        content: McpContentBlock::text(format!(
                            "Perform a rigorous spectroscopist dataset quality-control triage on workspace '{ws}' using peak list '{peaks}', sequence/reference '{seq}', and solver '{solver}'.\n\
                            1. Call `inspect_nmr_directory` on '{ws}' to verify experiment dimensionality, quadrature polarity, NUS schedules, and missing triple-resonance pathways.\n\
                            2. Call `read_peak_list_summary` on '{peaks}' to inspect 2D HSQC amide root stoichiometry, 3D peak counts, signs (`CA` vs `-CB` in HNCACB), and intensity availability.\n\
                            3. Call `evaluate_dataset_qc` on '{peaks}' + '{seq}' and examine `verdict` (`PASS`, `WARN`, `ABSTAIN`), `hsqc_3d_support_frac`, `aliphatic_support_frac`, `resolved_bidir_aliphatic_frac` (canonical gate >= 0.58), `corroborated_connectivity_frac` (P >= 3.5 nats), `hsqc_3d_rms_dh_ppm` / `hsqc_3d_rms_dn_ppm`, and `offset_consistency_ok`.\n\
                            4. Interpret per-residue confidences conservatively: when `verdict == WARN`, sub-0.80 calls carry `warn_sub_hc_uncalibrated = true`; when `protein_hc_gate_triggered == true` or `ABSTAIN`, confidences are capped below 0.80 (`0` high-confidence calls). Report observed cold-cohort precision caveats alongside actionable acquisition/referencing remedies."
                        )),
                    },
                ],
            })
        }
        "resolve-ambiguous-strips" => {
            let ws = require_workspace()?;
            let residues = get_opt("ambiguous_residues", "all low-confidence (<0.80) segments");
            let exps = get_opt("experiments", "HSQC,HNCACB,CBCACONH,HNCO,HNCACO");
            Ok(McpGetPromptResult {
                description: format!(
                    "Sequential (i, i-1) strip disambiguation for '{ws}' ({residues})"
                ),
                messages: vec![McpPromptMessage {
                    role: "user".to_string(),
                    content: McpContentBlock::text(format!(
                        "Resolve ambiguous backbone strip assignments in workspace '{ws}' focusing on [{residues}] across [{exps}].\n\
                        1. Inspect available peaks and shifts with `read_peak_list_summary` and `read_nmrstar_summary` (never use external 3D coordinates during sequence-only backbone assignment).\n\
                        2. Compare intraresidue `(i)` vs sequential `(i-1)` carbon ladders (`HNCACB` sign-inverted `CB` vs `CBCACONH` `i-1`-only `CA/CB`, and `HNCACO` vs `HNCO` `C'(i-1)`).\n\
                        3. Check deterministic primary-sequence covalent shift offsets (`Wishart 1995` pre-Proline `CA`/`CB`/`C'` upfield shifts) and unique landmark spin systems (`Gly` lacking `CB`, `Ala` upfield `CB ~ 19 ppm`, `Ser/Thr` downfield `CB ~ 63-70 ppm`).\n\
                        4. If connected to the live desktop workbench (`T15.2`), propose strip edits exclusively through Undo-logged curation commands so every change can be reverted in a single `Cmd/Ctrl+Z` step."
                    )),
                }],
            })
        }
        "deconvolve-1d-mixture-dosy" => {
            let ws = require_workspace()?;
            let solvent = get_opt("solvent", "D2O");
            let fit_mode = get_opt("fit_mode", "discrete-bic");
            Ok(McpGetPromptResult {
                description: format!(
                    "1D NMR multiplet deconvolution, qNMR, and DOSY workflow for '{ws}' ({solvent}, {fit_mode})"
                ),
                messages: vec![McpPromptMessage {
                    role: "user".to_string(),
                    content: McpContentBlock::text(format!(
                        "Analyze the 1D NMR and pseudo-2D diffusion (`DOSY`) dataset in workspace '{ws}' (solvent: '{solvent}', diffusion model: '{fit_mode}').\n\
                        1. Inspect the workspace via `inspect_nmr_directory` to identify 1D (`1H`/`13C`/`DEPT`/`19F`/`31P`) and pulsed-field-gradient diffusion (`difflist`/`gzlvl1`, `STE`/`LED`/`BPP-LED`) experiments.\n\
                        2. Verify zero/first-order phase (`PHC0`/`PHC1`), Whittaker/Bernstein baseline flatness, HSVD residual water suppression, and chemical-shift referencing against the Fulmer-2010 residual '{solvent}' peak.\n\
                        3. Deconvolve overlapping 1D multiplets with global pseudo-Voigt line shapes, extract recursive Hoye (1994) `J`-coupling trees with AB roofing correction, and propagate internal-standard `qNMR` uncertainties.\n\
                        4. For `DOSY`, run the reproducible `{fit_mode}` discrete 1-3 component Stejskal-Tanner / Wu-Johnson `BPP-LED` nonlinear fit with `BIC` order selection first to avoid inverse-Laplace spike splitting; only compare against opt-in second-derivative regularized `contin-ilt` when polydispersity is suspected."
                    )),
                }],
            })
        }
        "fit-cest-cpmg-exchange" => {
            let ws = require_workspace()?;
            let exp_type = get_opt("experiment_type", "CEST+CPMG");
            let fields = get_opt("field_mhz", "600,800");
            let states = get_opt("states", "2");
            Ok(McpGetPromptResult {
                description: format!(
                    "Invisible-state {exp_type} exchange analysis for '{ws}' ({states}-state, {fields} MHz)"
                ),
                messages: vec![McpPromptMessage {
                    role: "user".to_string(),
                    content: McpContentBlock::text(format!(
                        "Guide invisible excited-state conformational exchange analysis (`{exp_type}`, {states}-state model, fields: {fields} MHz) in workspace '{ws}'.\n\
                        1. Inspect acquisition headers and `vdlist`/`vclist`/`fqlist` arrays via `inspect_nmr_directory` (`decode_pulprog: true`) to confirm interleaved vs plane-queued pseudo-3D loop order and reference ($T_{{\\text{{relax}}}} = 0$ / unsaturated) planes.\n\
                        2. Verify locked-shape plane integration uncertainties from per-plane MAD noise and duplicate-delay/offset replicates.\n\
                        3. For `CPMG`, screen each residue against the flat null model (`AIC`/`BIC` and $\\Delta R_{{2,\\text{{eff}}}} \\ge 2.0\\text{{ s}}^{{-1}}$) before global Baldwin-2014 fitting across static fields ({fields} MHz) to resolve slow-vs-fast exchange $\\alpha$-scaling.\n\
                        4. For `CEST`/`DEST`, integrate the homogeneous Bloch-McConnell matrix exponential across dual $B_1$ nutation fields, inspect `(p_B, k_ex)` $\\chi^2$ surface identifiability, and compare excited-state shifts $\\Delta\\varpi_{{AB}}$ against homolog-firewalled torsion/random-coil hypotheses (`predict_homolog_free_torsions`)."
                    )),
                }],
            })
        }
        "analyze-metabolomics-cohort" => {
            let ws = require_workspace()?;
            let cohort = get_opt("cohort_path", "cohort.json");
            let biofluid = get_opt("biofluid", "urine");
            let driver = get_opt("driver_ppm", "top VIP biomarker apex");
            Ok(McpGetPromptResult {
                description: format!(
                    "Untargeted 1D NMR metabolomics & STOCSY workflow for '{ws}' ({biofluid}, '{cohort}')"
                ),
                messages: vec![McpPromptMessage {
                    role: "user".to_string(),
                    content: McpContentBlock::text(format!(
                        "Conduct a reproducible untargeted 1D NMR metabolomics and chemometric analysis in workspace '{ws}' on cohort '{cohort}' (`mask_preset: '{biofluid}'`, `STOCSY` driver: {driver}).\n\
                        1. Inspect '{ws}' with `inspect_nmr_directory` and run `run_metabolomics_chemometrics` on '{cohort}' with `mask_preset: '{biofluid}'`, `bucketing: 'adaptive-intelligent'` (De Meyer 2008 valley-seeking `AI-Binning`), `normalization: 'pqn'` (Dieterle 2006 Probabilistic Quotient Normalization), and `scaling: 'pareto'`.\n\
                        2. Screen unsupervised `PCA` scores against the 95% Hotelling $T^2$ ellipse and Jackson-Mudholkar $Q$-residual threshold before interpreting supervised models.\n\
                        3. Verify leak-free stratified $k$-fold `OPLS-DA` cross-validated $Q^2$ and Westerhuis (2008) label-permutation $p$-value (`is_validated == true`) so small-$N$/large-$P$ class separation is never overclaimed.\n\
                        4. Cross-check top `VIP` / Wiklund `S-plot` / Benjamini-Hochberg `FDR` biomarkers with Cloarec (2005) `STOCSY` covarying intra-metabolite multiplets (`stocsy_driver_ppm`) matched against the BMRB biofluid reference library, noting matrix/pH shift caveats."
                    )),
                }],
            })
        }
        "validate-and-dock-alphafold-model" => {
            let ws = require_workspace()?;
            let structure = get_opt("structure_path", "model.cif");
            let pae = get_opt("pae_path", "pae.json");
            let shifts = get_opt("shifts_path", "assigned.str");
            let restraints = get_opt("restraints_path", ".nmr_restraints.json");
            Ok(McpGetPromptResult {
                description: format!(
                    "Read-only integrative AlphaFold validation, PAE domain partitioning, and candidate pose re-scoring workflow for '{ws}' ('{structure}', '{pae}')"
                ),
                messages: vec![McpPromptMessage {
                    role: "user".to_string(),
                    content: McpContentBlock::text(format!(
                        "Validate the integrative structural NMR model '{structure}' + '{pae}' in workspace '{ws}' against experimental shifts '{shifts}' and optional restraint bundle '{restraints}' using read-only MCP tools (note: MCP tools perform validation and pose re-scoring only, not rigid-body docking).\n\
                        1. Call `af_concordance` with `structure_path: '{structure}'`, `shifts_path: '{shifts}'`, `pae_path: '{pae}'`, and `cluster_pae_domains: true` (never pass crystallographic thermal B-factors as `pLDDT`). Inspect Fowler-Williamson Spearman `rho_s`, `RMSD_rig`, `pae_domains` spectral rigid-domain blocks, and 4-class per-residue concordance (`ConcordantOrdered`, `ConcordantDisordered`, `ConditionalFoldingOrCrystalArtifact`, and `DynamicHingeOrAltState`).\n\
                        2. Call `predict_structure_shifts` on `structure_path: '{structure}'` enforcing the mandatory 4-layer `HomologFirewall` (`max_seq_identity <= 0.25`, `TM-score < 0.50`, recording `exclusion_list_sha256`). Sequence-only backbone assignment tools (`evaluate_dataset_qc`) remain strictly decoupled from 3D coordinates.\n\
                        3. When pre-computed candidate complex poses (`.cif`/`.pdb`) and an interface restraint bundle `restraints_path: '{restraints}'` (or individual `csp_path`/`noe_path`/`pre_path`/`rdc_path`/`pcs_path` tables) are present, call `score_cofold_poses` with `rdc_free_fraction: 0.20` (`ByPeptidePlane` `RdcFree` holdout): verify `rSASA >= 0.20` surface CSP pocket vs core allostery, `InconclusiveOrAllViolated` decoy abstention, and single-medium dipolar candor (a single alignment medium carries 4-fold Saupe cone degeneracy and zero translational sensitivity).\n\
                        4. When invisible minor-state relaxation dispersion or saturation transfer data are available, call `classify_excited_state` (`>= 4` distinct residues, discrete-scan marginalized `BIC` and Kass-Raftery `2 ln BF` across endpoint-only hypotheses over signed `CEST` and folded-Student-t5 unsigned `CPMG` differential shifts)."
                    )),
                }],
            })
        }
        _ => Err(JsonRpcError {
            code: ERR_INVALID_PARAMS,
            message: format!("unknown spectroscopist prompt '{name}'"),
            data: None,
        }),
    }
}

// ============================================================================
// Client Configuration Generator (`T15.3`)
// ============================================================================

/// Target AI coding/scientific assistant client for MCP configuration export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum McpClientTarget {
    Antigravity,
    ClaudeDesktop,
    Cursor,
}

impl McpClientTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::ClaudeDesktop => "claude-desktop",
            Self::Cursor => "cursor",
        }
    }
}

/// Transport profile for generated MCP client configurations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum McpClientMode {
    /// Launch `ferric mcp` over `stdio` confined to `workspace_roots`.
    Stdio {
        command: String,
        workspace_roots: Vec<String>,
        access_mode: McpAccessMode,
    },
    /// Connect to a live authenticated loopback `nmr-gui` desktop HTTP bridge (`127.0.0.1`).
    HttpBridge {
        endpoint_url: String,
        bearer_token: String,
        access_mode: McpAccessMode,
    },
}

/// Generate a validated client-specific `mcpServers` JSON configuration object for `Antigravity`,
/// `ClaudeDesktop`, or `Cursor` in either `Stdio` CLI mode or `HttpBridge` desktop token mode.
pub fn generate_mcp_client_config(
    target: McpClientTarget,
    mode: &McpClientMode,
) -> Result<Value, String> {
    match mode {
        McpClientMode::Stdio {
            command,
            workspace_roots,
            access_mode,
        } => {
            if command.trim().is_empty() {
                return Err("MCP stdio binary command must not be empty".to_string());
            }
            if workspace_roots.is_empty() || workspace_roots.iter().any(|r| r.trim().is_empty()) {
                return Err(
                    "at least one non-empty workspace root is required for stdio MCP config"
                        .to_string(),
                );
            }

            let mut args = vec![
                "mcp".to_string(),
                "--transport".to_string(),
                "stdio".to_string(),
            ];
            for root in workspace_roots {
                args.push("--workspace".to_string());
                args.push(root.clone());
            }
            args.push(access_mode.cli_flag().to_string());

            let server_entry = match target {
                McpClientTarget::Antigravity => json!({
                    "command": command,
                    "args": args,
                    "env": {
                        "NMR_MCP_ACCESS_MODE": access_mode.as_str()
                    }
                }),
                McpClientTarget::ClaudeDesktop | McpClientTarget::Cursor => json!({
                    "command": command,
                    "args": args,
                }),
            };

            Ok(json!({
                "mcpServers": {
                    "ferric": server_entry
                }
            }))
        }
        McpClientMode::HttpBridge {
            endpoint_url,
            bearer_token,
            access_mode,
        } => {
            let url = endpoint_url.trim();
            let lower = url.to_ascii_lowercase();
            let is_loopback = lower.starts_with("http://127.0.0.1:")
                || lower == "http://127.0.0.1"
                || lower.starts_with("http://127.0.0.1/")
                || lower.starts_with("http://localhost:")
                || lower == "http://localhost"
                || lower.starts_with("http://localhost/")
                || lower.starts_with("http://[::1]:")
                || lower == "http://[::1]"
                || lower.starts_with("http://[::1]/");
            if !is_loopback {
                return Err(format!(
                    "HTTP bridge URL '{url}' must target loopback (http://127.0.0.1 or http://localhost)"
                ));
            }
            if bearer_token.trim().is_empty() {
                return Err("HTTP bridge bearer_token must not be empty".to_string());
            }

            let auth_header = format!("Bearer {}", bearer_token.trim());
            let server_entry = match target {
                McpClientTarget::Antigravity => json!({
                    "serverUrl": url,
                    "headers": {
                        "Authorization": auth_header,
                        "X-Nmr-Access-Mode": access_mode.as_str()
                    }
                }),
                McpClientTarget::ClaudeDesktop => json!({
                    "transport": "streamable-http",
                    "url": url,
                    "headers": {
                        "Authorization": auth_header
                    }
                }),
                McpClientTarget::Cursor => json!({
                    "url": url,
                    "headers": {
                        "Authorization": auth_header
                    }
                }),
            };

            Ok(json!({
                "mcpServers": {
                    "ferric-workbench": server_entry
                }
            }))
        }
    }
}

/// Serialize `generate_mcp_client_config` as formatted pretty-printed JSON.
pub fn generate_mcp_client_config_pretty(
    target: McpClientTarget,
    mode: &McpClientMode,
) -> Result<String, String> {
    let val = generate_mcp_client_config(target, mode)?;
    serde_json::to_string_pretty(&val).map_err(|e| format!("failed to format config JSON: {e}"))
}

// ============================================================================
// Internal Schema & Parsing Helpers
// ============================================================================

fn builtin_tool_descriptors() -> Vec<McpToolDescriptor> {
    let mut tools = vec![
        McpToolDescriptor {
            name: "inspect_nmr_directory".to_string(),
            description: "Classify a sandboxed NMR workspace folder or archive (Bruker pdata/ser/pulseprogram, Varian procpar, NMRPipe, Sparky .ucsf, FASTA, NMR-STAR, NEF) and decode acquisition physics.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path inside the allowed workspace root (defaults to '.')."
                    },
                    "decode_pulprog": {
                        "type": "boolean",
                        "description": "Whether to run executed pulseprogram / procpar physics interpretation (default: true)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Inspect NMR Workspace & Pulse Programs".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "read_nmrstar_summary".to_string(),
            description: "Parse a sandboxed NMR-STAR v2.1/v3 file and summarize primary sequence, Proline count, backbone/sidechain chemical shift completeness, and ambiguity codes.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or sandboxed path to the .str file."
                    },
                    "entity": {
                        "type": "string",
                        "description": "Optional Entity_ID selector."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Read NMR-STAR Chemical Shift Summary".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "read_peak_list_summary".to_string(),
            description: "Parse a sandboxed peak list TSV and summarize per-experiment peak counts, dimensions, signs, chemical-shift spans, and assembled HSQC spin systems.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative or sandboxed path to the peak list .tsv file."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Read Peak List TSV Summary".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "evaluate_dataset_qc".to_string(),
            description: "Compute DatasetQcReport completeness, unlabelled chemical-shift offset consistency, root-to-3D linewidth/registration RMS, SNR dynamic range, and protein-level HC gate warnings.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "peaks_path": {
                        "type": "string",
                        "description": "Sandboxed path to the peak list TSV."
                    },
                    "sequence": {
                        "type": "string",
                        "description": "One-letter protein sequence or FASTA text."
                    },
                    "star_path": {
                        "type": "string",
                        "description": "Optional sandboxed NMR-STAR file supplying the sequence when 'sequence' is omitted."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed (default: 0)."
                    }
                },
                "required": ["peaks_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Evaluate Dataset Quality Control".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "predict_homolog_free_torsions".to_string(),
            description: "Predict post-assignment backbone (phi, psi) and optional chi1 torsion restraints from NMR-STAR shifts using 3-mer/9-mer matching under the mandatory <=25% HomologFirewall.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "star_path": {
                        "type": "string",
                        "description": "Sandboxed path to the assigned NMR-STAR (.str) file."
                    },
                    "exclude_pdb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query PDB IDs to exclude in Layer 1."
                    },
                    "exclude_bmrb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query BMRB IDs to exclude in Layer 1."
                    },
                    "exclude_uniprot_id": {
                        "type": "string",
                        "description": "Optional UniProt accession to exclude in Layer 1."
                    },
                    "exclude_family_id": {
                        "type": "string",
                        "description": "Optional protein family identifier to exclude in Layer 1."
                    },
                    "exclude_topology_id": {
                        "type": "string",
                        "description": "Optional CATH/ECOD topology identifier to exclude in Layer 2."
                    },
                    "max_seq_identity": {
                        "type": "number",
                        "description": "Maximum sequence identity cutoff in [0.05, 0.25] (default: 0.25; values > 0.25 are rejected)."
                    },
                    "include_chi1": {
                        "type": "boolean",
                        "description": "Include sidechain chi1 predictions (default: false)."
                    }
                },
                "required": ["star_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Predict Homolog-Firewalled Torsion Restraints".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "fit_relaxation_or_exchange".to_string(),
            description: "Fit sandboxed Phase 13 15N/13C exponential R1/R2 relaxation series, 2-state Bloch-McConnell CEST/DEST profiles, or multi-field Baldwin-2014 CPMG dispersion curves.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["relaxation", "cest", "cpmg"],
                        "description": "Kinetic or relaxation fitting family ('relaxation', 'cest', or 'cpmg')."
                    },
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a relaxation TSV/NEF, CEST profile TSV, or CPMG series TSV."
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of sandboxed TSV paths for multi-field CPMG or multi-B1 CEST global fits."
                    },
                    "mc_replicates": {
                        "type": "integer",
                        "description": "Monte Carlo replicates for R1/R2 confidence intervals (default: 200)."
                    },
                    "cpmg_model": {
                        "type": "string",
                        "description": "CPMG dispersion model ('baldwin2014' default, 'cr72', 'lm63', 'numerical', or 'flat')."
                    },
                    "compute_chi2_surface": {
                        "type": "boolean",
                        "description": "Compute 2D (p_B, k_ex) chi2 profile grid for CEST (default: false)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed."
                    }
                },
                "required": ["mode"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Fit R1/R2 Relaxation or CEST/CPMG Exchange".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "track_csp_titration".to_string(),
            description: "Track fast-exchange 2D HSQC/HMQC chemical-shift perturbation trajectories via Kuhn-Munkres assignment and fit global 1:1 tight-binding quadratic K_d.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "apo_star_path": {
                        "type": "string",
                        "description": "Sandboxed NMR-STAR (.str) file providing assigned apo amide/methyl shifts."
                    },
                    "apo_peaks_path": {
                        "type": "string",
                        "description": "Alternative sandboxed 4-column assigned apo TSV (seq_id, res_name, h_ppm, n_ppm)."
                    },
                    "nucleus_mode": {
                        "type": "string",
                        "enum": ["amide", "methyl"],
                        "description": "Heteronuclear scaling mode ('amide' 1H-15N default or 'methyl' 1H-13C)."
                    },
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": { "type": "string" },
                                "protein_conc_um": { "type": "number" },
                                "ligand_conc_um": { "type": "number" },
                                "peaks_path": { "type": "string" }
                            },
                            "required": ["protein_conc_um", "ligand_conc_um", "peaks_path"],
                            "additionalProperties": false
                        },
                        "description": "Ordered ligand titration steps referencing sandboxed 2D peak TSV files."
                    },
                    "max_step_csp_ppm": {
                        "type": "number",
                        "description": "Maximum single-step combined shift jump in ppm (default: 0.45)."
                    },
                    "n_mc": {
                        "type": "integer",
                        "description": "Monte Carlo replicates for 95% K_d confidence intervals (default: 200)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed."
                    }
                },
                "required": ["steps"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Track CSP Titration & Fit Global K_d".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "analyze_nmr1d_spectrum".to_string(),
            description: "Analyze a sandboxed 1D NMR spectrum or FID (Bruker pdata/fid, JCAMP-DX, TSV, JSON): Fulmer-2010 solvent/impurity matching, pseudo-Voigt deconvolution, and Hoye J-coupling multiplet trees.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to the 1D spectrum or FID directory/file."
                    },
                    "mhz": {
                        "type": "number",
                        "description": "Optional spectrometer observe frequency override in MHz."
                    },
                    "solvent": {
                        "type": "string",
                        "description": "Optional deuterated solvent ('CDCl3', 'D2O', 'DMSO-d6', 'CD3OD', etc.)."
                    },
                    "calibrate_solvent": {
                        "type": "boolean",
                        "description": "Auto-lock chemical-shift axis to residual solvent peak (default: false)."
                    },
                    "match_impurities": {
                        "type": "boolean",
                        "description": "Screen picked peaks against Fulmer-2010 trace impurities."
                    },
                    "deconvolve": {
                        "type": "boolean",
                        "description": "Run pseudo-Voigt lineshape deconvolution (default: true)."
                    },
                    "min_snr": {
                        "type": "number",
                        "description": "Minimum peak-picking SNR threshold (default: 6.0)."
                    },
                    "multiplet_regions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "low_ppm": { "type": "number" },
                                "high_ppm": { "type": "number" },
                                "proton_count": { "type": "integer" },
                                "label": { "type": "string" }
                            },
                            "required": ["low_ppm", "high_ppm"],
                            "additionalProperties": false
                        },
                        "description": "Optional 1H chemical-shift windows for recursive J-coupling tree extraction."
                    },
                    "journal_style": {
                        "type": "string",
                        "enum": ["acs", "joc", "rsc", "nature"],
                        "description": "Publication report style when multiplet_regions is provided (default: 'acs')."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Analyze 1D NMR Spectrum & Multiplets".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "fit_dosy_diffusion".to_string(),
            description: "Fit sandboxed pulsed-field-gradient DOSY diffusion decays via BIC/AIC discrete Stejskal-Tanner multi-exponential models, Stokes-Einstein R_h / MW, and opt-in Tikhonov ILT.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a Bruker/Varian DOSY directory or DOSY decay JSON file."
                    },
                    "solvent": {
                        "type": "string",
                        "description": "Solvent viscosity preset ('D2O' default, 'H2O', 'CDCl3', 'DMSO-d6', 'CD3OD', 'CD3CN')."
                    },
                    "temperature_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "compactness_class": {
                        "type": "string",
                        "enum": ["small-molecule", "globular-protein", "expanded-polymer"],
                        "description": "Empirical power-law MW compactness regime (default: 'small-molecule')."
                    },
                    "max_components": {
                        "type": "integer",
                        "description": "Maximum discrete exponential components K_max in 1..=3 (default: 2)."
                    },
                    "criterion": {
                        "type": "string",
                        "enum": ["bic", "aic"],
                        "description": "Model selection criterion (default: 'bic')."
                    },
                    "bootstrap_samples": {
                        "type": "integer",
                        "description": "Bootstrap replicates for 95% D confidence intervals (default: 64)."
                    },
                    "include_ilt": {
                        "type": "boolean",
                        "description": "Include opt-in second-derivative Tikhonov NNLS ILT distribution (default: false)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Fit DOSY Diffusion & Hydrodynamic Radius".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "run_metabolomics_chemometrics".to_string(),
            description: "Run untargeted 1D NMR metabolomics chemometrics on a sandboxed cohort JSON or manifest TSV: AI-Binning, PQN normalization, Pareto PCA, leak-free OPLS-DA permutation validation, and STOCSY BMRB matching.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a cohort JSON file or 3-column manifest TSV (sample_id, group, path)."
                    },
                    "mask_preset": {
                        "type": "string",
                        "enum": ["urine", "serum-plasma", "aqueous-minimal", "none"],
                        "description": "Biofluid solvent/water/urea exclusion mask (default: 'urine')."
                    },
                    "bucketing": {
                        "type": "string",
                        "enum": ["adaptive-intelligent", "uniform"],
                        "description": "Spectral bucketing method ('adaptive-intelligent' AI-Binning default or 'uniform')."
                    },
                    "bin_width_ppm": {
                        "type": "number",
                        "description": "Uniform bucket width in ppm when bucketing='uniform' (default: 0.04)."
                    },
                    "normalization": {
                        "type": "string",
                        "enum": ["pqn", "tsa", "internal-standard", "none"],
                        "description": "Sample dilution normalization ('pqn' default)."
                    },
                    "scaling": {
                        "type": "string",
                        "enum": ["pareto", "uv", "mean", "none"],
                        "description": "Feature scaling ('pareto' default)."
                    },
                    "pca_components": {
                        "type": "integer",
                        "description": "Number of PCA components (default: 3)."
                    },
                    "opls_orthogonal_components": {
                        "type": "integer",
                        "description": "Number of orthogonal OPLS-DA components (default: 1)."
                    },
                    "cv_folds": {
                        "type": "integer",
                        "description": "Stratified cross-validation folds (default: 5)."
                    },
                    "permutations": {
                        "type": "integer",
                        "description": "Label permutation count for OPLS-DA validation (default: 40)."
                    },
                    "stocsy_driver_ppm": {
                        "type": "number",
                        "description": "Optional driver chemical shift in ppm for STOCSY covariance/correlation."
                    },
                    "top_k_biomarkers": {
                        "type": "integer",
                        "description": "Number of ranked VIP/S-plot/BH-FDR biomarkers to return (default: 10)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Run 1D Metabolomics Chemometrics & STOCSY".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "reaction_detect_drift".to_string(),
            description: "Detect cross-acquisition reacting-mixture intensity changes and chemical-shift drift via Mann-Kendall, Theil-Sen slopes, and Benjamini-Hochberg FDR control on a demo or sandboxed reaction series.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "demo": {
                        "type": "boolean",
                        "description": "Use built-in 5-component synthetic reaction series (mutually exclusive with 'path')."
                    },
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a stacked CSV/TSV, JCAMP-DX (.jdx), or reaction directory."
                    },
                    "ref_ppm": {
                        "type": "number",
                        "description": "Optional internal-reference peak shift (ppm) for alignment and exclusion."
                    },
                    "fdr": {
                        "type": "number",
                        "description": "Benjamini-Hochberg FDR threshold in (0, 1] (default: 0.05)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Detect Reaction Drift & Trends".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "zz_exchange_fit".to_string(),
            description: "Fit 15N ZZ-exchange / z-exchange / EXSY intensity tables (two-state, TROSY 4-op, or Miloushev X(T)), surfacing parser warnings (X2) and eta_assumption alongside fitted rates (X3).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "table_text": { "type": "string", "description": "Inline CSV/TSV ZZ-exchange intensity table." },
                    "path": { "type": "string", "description": "Sandboxed path to CSV/TSV intensity table." },
                    "residue": { "type": "string", "description": "Default residue label for headerless tables, or comma-separated residue filter for multi-residue tables." },
                    "pulse_sequence": { "type": "string", "enum": ["conventional", "trosy"] },
                    "model": { "type": "string", "enum": ["two-state", "trosy-4op", "miloushev"] },
                    "eta_mode": { "type": "string", "enum": ["ratio", "fixed-ratio", "shared-r1", "unit"] },
                    "eta_ratio": { "type": "number" },
                    "eta_ratio_sd": { "type": "number" },
                    "per_state": { "type": "boolean" },
                    "known_pb_over_pa": { "type": "number" },
                    "mc_replicates": { "type": "integer", "minimum": 0, "maximum": 500 }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Fit 15N ZZ-Exchange Kinetics".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "zz_exchange_global".to_string(),
            description: "Global multi-residue 15N ZZ-exchange fit (shared product with R-1 df in ratio mode; shared k_AB/k_BA in fixed-ratio/shared-r1/unit modes) with F-test and dAICc/dBIC, surfacing parser warnings (X2) and eta_assumption (X3).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "table_text": { "type": "string" },
                    "path": { "type": "string" },
                    "residue": { "type": "string", "description": "Optional comma-separated residue filter (all requested residues must exist; >= 2 required)." },
                    "pulse_sequence": { "type": "string", "enum": ["conventional", "trosy"] },
                    "model": { "type": "string", "enum": ["two-state"] },
                    "eta_mode": { "type": "string", "enum": ["ratio", "fixed-ratio", "shared-r1", "unit"] },
                    "eta_ratio": { "type": "number" },
                    "eta_ratio_sd": { "type": "number" },
                    "mc_replicates": { "type": "integer", "minimum": 0, "maximum": 500 },
                    "alpha": { "type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0 }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Global 15N ZZ-Exchange Fit".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "reaction_fit_kinetics".to_string(),
            description: "Extract qNMR ROI concentration trajectories and fit analytical/ODE kinetic models with AICc/BIC model selection on a demo or sandboxed reaction series.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "demo": {
                        "type": "boolean",
                        "description": "Use built-in 5-component synthetic reaction series (mutually exclusive with 'path')."
                    },
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a stacked CSV/TSV, JCAMP-DX (.jdx), or reaction directory."
                    },
                    "ref_ppm": {
                        "type": "number",
                        "description": "Optional internal-reference peak shift (ppm) for alignment and qNMR scaling."
                    },
                    "ref_conc": {
                        "type": "number",
                        "description": "Optional known internal-reference concentration (> 0)."
                    },
                    "model": {
                        "type": "string",
                        "enum": ["auto", "none", "zero", "first", "reversible", "consecutive", "second-homo", "second-hetero", "abip"],
                        "description": "Kinetic model to fit (default: 'auto' AICc selection)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Fit Reaction Kinetics".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "reaction_mcr_als".to_string(),
            description: "Run SVD Malinowski IND rank estimation and non-negative unimodal MCR-ALS curve resolution on a demo or sandboxed reaction series.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "demo": {
                        "type": "boolean",
                        "description": "Use built-in 5-component synthetic reaction series (mutually exclusive with 'path')."
                    },
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to a stacked CSV/TSV, JCAMP-DX (.jdx), or reaction directory."
                    },
                    "ref_ppm": {
                        "type": "number",
                        "description": "Optional internal-reference peak shift (ppm) for alignment."
                    },
                    "rank": {
                        "type": "integer",
                        "description": "Chemical rank >= 1 (default: automatic SVD Malinowski IND estimate)."
                    },
                    "ppm_lo": {
                        "type": "number",
                        "description": "Lower ppm bound for optional spectral sub-window (requires ppm_hi)."
                    },
                    "ppm_hi": {
                        "type": "number",
                        "description": "Upper ppm bound for optional spectral sub-window (requires ppm_lo)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Run Reaction MCR-ALS".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "af_concordance".to_string(),
            description: "Validate a sandboxed AlphaFold or 3D structure (.cif/.pdb + optional PAE JSON) against solution NMR shifts (.str/.nef) and optional Lipari-Szabo S^2: Fowler-Williamson Spearman rho_s, RMSD_rig, 4-class discordance taxonomy, HomologFirewall audit, and spectral PAE rigid-domain partitioning.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "structure_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to the .cif, .mmcif, or .pdb structure file."
                    },
                    "shifts_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to the assigned NMR-STAR (.str) or NEF (.nef) shift file."
                    },
                    "pae_path": {
                        "type": "string",
                        "description": "Optional sandboxed workspace path to an AFDB, ColabFold, or AF3 PAE JSON file."
                    },
                    "s2_path": {
                        "type": "string",
                        "description": "Optional sandboxed workspace path to a modelfree.tsv Lipari-Szabo S^2 file."
                    },
                    "chain_id": {
                        "type": "string",
                        "description": "Optional target polymer chain identifier."
                    },
                    "force_bfactor_plddt": {
                        "type": "boolean",
                        "description": "Override experimental EXPDTA B-factor guard and treat B_iso/tempFactor as pLDDT (default: false)."
                    },
                    "sample_ph": {
                        "type": "number",
                        "description": "Optional sample pH for random-coil titration baseline."
                    },
                    "temperature_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "exclude_pdb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query PDB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_bmrb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query BMRB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_uniprot_id": {
                        "type": "string",
                        "description": "Optional UniProt accession excluded in HomologFirewall Layer 1."
                    },
                    "exclude_topology_id": {
                        "type": "string",
                        "description": "Optional CATH/ECOD topology identifier excluded in HomologFirewall Layer 2."
                    },
                    "max_seq_identity": {
                        "type": "number",
                        "description": "Maximum sequence identity cutoff in [0.05, 0.25] (default: 0.25; values > 0.25 are rejected)."
                    },
                    "cluster_pae_domains": {
                        "type": "boolean",
                        "description": "Partition rigid PAE domains when pae_path is provided (default: true)."
                    }
                },
                "required": ["structure_path", "shifts_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Validate AlphaFold vs Solution NMR Concordance".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "predict_structure_shifts".to_string(),
            description: "Predict 6-nucleus backbone (H, N, CA, CB, C', HA) and optional ILVMAT methyl chemical shifts from a sandboxed 3D structure (.cif/.pdb) using Haigh-Mallion ring currents, H-bonds, peptide anisotropy, and firewalled Fourier torsion surfaces under the mandatory <=25% HomologFirewall (TM-score < 0.50).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "structure_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to the .cif, .mmcif, or .pdb structure file."
                    },
                    "sample_ph": {
                        "type": "number",
                        "description": "Sample pH (default: 6.5)."
                    },
                    "temperature_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "include_methyl_ilvmat": {
                        "type": "boolean",
                        "description": "Include ILVMAT sidechain methyl (1H^m, 13C^m) predictions (default: false)."
                    },
                    "force_bfactor_plddt": {
                        "type": "boolean",
                        "description": "Force B_iso/tempFactor interpretation as pLDDT on experimental headers (default: false)."
                    },
                    "exclude_pdb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query PDB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_bmrb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query BMRB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_uniprot_id": {
                        "type": "string",
                        "description": "Optional UniProt accession excluded in HomologFirewall Layer 1."
                    },
                    "exclude_family_id": {
                        "type": "string",
                        "description": "Optional family identifier excluded in HomologFirewall Layer 1."
                    },
                    "exclude_topology_id": {
                        "type": "string",
                        "description": "Optional CATH/ECOD topology identifier excluded in HomologFirewall Layer 2."
                    },
                    "max_seq_identity": {
                        "type": "number",
                        "description": "Maximum sequence identity cutoff in [0.05, 0.25] (default: 0.25; values > 0.25 are rejected)."
                    }
                },
                "required": ["structure_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Predict Homolog-Firewalled 3D Structure Chemical Shifts".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "score_cofold_poses".to_string(),
            description: "Re-score and rank candidate co-folded complex poses (.cif/.pdb from AlphaFold 3, Boltz-2, or docking) against sandboxed CSP, intermolecular NOE, PRE, RDC (20% ByPeptidePlane Q_free), and PCS restraints with InconclusiveOrAllViolated decoy abstention.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pose_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Sandboxed workspace paths to candidate complex .cif / .pdb poses."
                    },
                    "apo_structure_path": {
                        "type": "string",
                        "description": "Optional sandboxed apo receptor .cif / .pdb path for differential shift & rSASA evaluation."
                    },
                    "restraints_path": {
                        "type": "string",
                        "description": "Optional sandboxed <prefix>.nmr_restraints.json bundle path."
                    },
                    "csp_path": {
                        "type": "string",
                        "description": "Optional sandboxed per-residue CSP TSV path."
                    },
                    "noe_path": {
                        "type": "string",
                        "description": "Optional sandboxed intermolecular NOE TSV path."
                    },
                    "pre_path": {
                        "type": "string",
                        "description": "Optional sandboxed paramagnetic PRE TSV path."
                    },
                    "rdc_path": {
                        "type": "string",
                        "description": "Optional sandboxed RDC TSV or NEF path."
                    },
                    "pcs_path": {
                        "type": "string",
                        "description": "Optional sandboxed PCS TSV path."
                    },
                    "ligand_smiles": {
                        "type": "string",
                        "description": "Optional small-molecule ligand SMILES for Hueckel aromatic ring-current scoring."
                    },
                    "receptor_chain_id": {
                        "type": "string",
                        "description": "Optional receptor chain identifier (default: 'A')."
                    },
                    "partner_chain_id": {
                        "type": "string",
                        "description": "Optional partner/ligand chain identifier."
                    },
                    "rdc_free_fraction": {
                        "type": "number",
                        "description": "ByPeptidePlane RdcFree holdout fraction (default: 0.20)."
                    },
                    "exclude_pdb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query PDB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_bmrb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query BMRB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_uniprot_id": {
                        "type": "string",
                        "description": "Optional UniProt accession excluded in HomologFirewall Layer 1."
                    },
                    "exclude_family_id": {
                        "type": "string",
                        "description": "Optional family identifier excluded in HomologFirewall Layer 1."
                    },
                    "exclude_topology_id": {
                        "type": "string",
                        "description": "Optional CATH/ECOD topology identifier excluded in HomologFirewall Layer 2."
                    },
                    "max_seq_identity": {
                        "type": "number",
                        "description": "Maximum sequence identity cutoff in [0.05, 0.25] (default: 0.25; values > 0.25 are rejected)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic PRNG seed (default: 0)."
                    }
                },
                "required": ["pose_paths"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Score Co-Folded Complex Poses with NMR Restraints".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "classify_excited_state".to_string(),
            description: "Classify sparsely populated invisible excited states from signed (CEST/R1rho) and/or unsigned (CPMG |Delta_omega_AB|) differential chemical shifts (>= 4 distinct residues, duplicate (chain,seq_id,atom) rejected) via discrete-scan marginalized BIC and Kass-Raftery Bayes factors across endpoint-only LocalUnfolding, XxxProCisTrans, RotamerOrHisTautomerFlip, and Alternate3DConformer hypotheses (no partial-unfolding fraction or population parameter is fitted).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "shifts_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to ground-state assigned shifts (.str or .nef)."
                    },
                    "structure_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to ground-state 3D coordinates (.cif or .pdb)."
                    },
                    "exchange_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to the CEST / CPMG / R1rho differential shift TSV. Optional site_role column: rows tagged 'control' are non-exchanging reference sites (expected dw = 0) whose chi^2 calibrates dw_err_ppm. Atoms outside the supported nucleus set are rejected."
                    },
                    "alt_structure_paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional sandboxed workspace paths to candidate alternative 3D conformers (.cif/.pdb) for H4."
                    },
                    "sample_ph": {
                        "type": "number",
                        "description": "Sample pH (default: 6.5)."
                    },
                    "temperature_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "exclude_pdb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query PDB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_bmrb_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Query BMRB IDs excluded in HomologFirewall Layer 1."
                    },
                    "exclude_uniprot_id": {
                        "type": "string",
                        "description": "Optional UniProt accession excluded in HomologFirewall Layer 1."
                    },
                    "exclude_family_id": {
                        "type": "string",
                        "description": "Optional family identifier excluded in HomologFirewall Layer 1."
                    },
                    "exclude_topology_id": {
                        "type": "string",
                        "description": "Optional CATH/ECOD topology identifier excluded in HomologFirewall Layer 2."
                    },
                    "max_seq_identity": {
                        "type": "number",
                        "description": "Maximum sequence identity cutoff in [0.05, 0.25] (default: 0.25; values > 0.25 are rejected)."
                    }
                },
                "required": ["structure_path", "exchange_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Classify Excited-State Structural Hypotheses (CEST/CPMG)".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "write_curated_peak_tsv".to_string(),
            description: "Write a validated, curated peak list TSV inside a sandboxed workspace directory (requires ReadWrite access mode).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Sandboxed relative destination path for the curated .tsv file."
                    },
                    "source_peaks_path": {
                        "type": "string",
                        "description": "Optional existing sandboxed .tsv file to filter."
                    },
                    "peaks_tsv": {
                        "type": "string",
                        "description": "Optional inline peak TSV text when 'source_peaks_path' is not used."
                    },
                    "exclude_indices": {
                        "type": "array",
                        "items": { "type": "integer" },
                        "description": "Zero-based peak indices to exclude from the output."
                    },
                    "filter_experiments": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional allowlist of experiment names to retain."
                    }
                },
                "required": ["output_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Write Curated Peak List TSV".to_string(),
                read_only_hint: false,
                destructive_hint: true,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "export_nmrstar_shifts".to_string(),
            description: "Export assigned chemical shifts to a sandboxed NMR-STAR v3 (.str) file inside the workspace (requires ReadWrite access mode).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Sandboxed relative destination path for the exported .str file."
                    },
                    "source_star_path": {
                        "type": "string",
                        "description": "Optional existing sandboxed .str file used as base sequence/shifts."
                    },
                    "sequence": {
                        "type": "string",
                        "description": "One-letter or FASTA protein sequence when creating a new NMR-STAR table."
                    },
                    "first_seq_id": {
                        "type": "integer",
                        "description": "Starting Seq_ID for 'sequence' (default: 1)."
                    },
                    "shifts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "seq_id": { "type": "integer" },
                                "atom": { "type": "string" },
                                "val": { "type": "number" },
                                "confidence": { "type": "number" }
                            },
                            "required": ["seq_id", "atom", "val"]
                        },
                        "description": "Chemical shift rows to insert or update."
                    },
                    "header_comment": {
                        "type": "string",
                        "description": "Optional provenance header comment."
                    }
                },
                "required": ["output_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Export NMR-STAR v3 Chemical Shifts".to_string(),
                read_only_hint: false,
                destructive_hint: true,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
    ];
    tools.extend(region_lasso_tool_descriptors());
    tools.extend(project_tool_descriptors());
    tools
}

fn strip_forbidden_project_text(raw: &str, max_chars: usize) -> String {
    raw.chars()
        .filter(|ch| !is_forbidden_output_char(*ch))
        .take(max_chars)
        .collect()
}

fn sanitize_mcp_project_id(raw: &str) -> String {
    let mut id = String::with_capacity(raw.len().max(1));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            id.push(ch.to_ascii_lowercase());
        } else {
            id.push('-');
        }
    }
    let trimmed = id.trim_matches('-');
    if trimmed.is_empty() {
        "project".to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_optional_bool_arg(
    args: &Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, McpCallToolResult> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(McpCallToolResult::domain_error(
            "invalid_arguments",
            format!("'{key}' must be a boolean"),
        )),
    }
}

fn parse_mcp_overwrite_flag(args: &Map<String, Value>) -> Result<bool, McpCallToolResult> {
    parse_optional_bool_arg(args, "overwrite", false)
}

fn parse_mcp_storage_mode(raw: &str) -> Result<StorageMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto-hybrid" | "auto_hybrid" | "hybrid" => Ok(StorageMode::AutoHybrid {
            max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
        }),
        "embedded" | "embed" => Ok(StorageMode::Embedded),
        "linked" | "link" => Ok(StorageMode::Linked),
        "compact" => Ok(StorageMode::Compact),
        other => Err(format!(
            "unknown storage mode {other:?}; expected auto-hybrid, embedded, linked, or compact"
        )),
    }
}

fn write_project_atomic_mcp(
    path: &Path,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(), McpCallToolResult> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static MCP_TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                return Err(McpCallToolResult::domain_error(
                    "io_error",
                    structured_parse_error("io_error", &e.to_string()),
                ));
            }
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project.ferric");
    let seq = MCP_TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> Result<(), io::Error> {
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        if overwrite {
            fs::rename(&tmp_path, path)?;
        } else {
            match fs::hard_link(&tmp_path, path) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_path);
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::Unsupported
                            | io::ErrorKind::PermissionDenied
                            | io::ErrorKind::InvalidInput
                    ) =>
                {
                    let _ = fs::remove_file(&tmp_path);
                    let write_dst = {
                        let mut dst = fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(path)?;
                        dst.write_all(bytes).and_then(|()| dst.sync_all())
                    };
                    if let Err(werr) = write_dst {
                        let _ = fs::remove_file(path);
                        return Err(werr);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        if !overwrite && err.kind() == io::ErrorKind::AlreadyExists {
            return Err(McpCallToolResult::domain_error(
                "already_exists",
                "output file already exists; pass overwrite=true to replace it",
            ));
        }
        return Err(McpCallToolResult::domain_error(
            "io_error",
            structured_parse_error("io_error", &err.to_string()),
        ));
    }
    Ok(())
}

/// Phase 31 tool descriptors for `.ferric` / `.ferric-template` project workflows.
pub fn project_tool_descriptors() -> Vec<McpToolDescriptor> {
    vec![
        McpToolDescriptor {
            name: "project_inspect".to_string(),
            description: "Inspect a sandboxed .ferric or .ferric-template project manifest, storage policy, spectrum inventory, and provenance count without decompressing bulk spectrum arrays.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to the .ferric or .ferric-template archive."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Inspect FERRIC Project Manifest".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "project_list_starters".to_string(),
            description: "List all 8 built-in synthetic/open starting points with IDs, categories, descriptions, and tags.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "List Built-In Starting Points".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "project_diff".to_string(),
            description: "Compute a semantic diff (metadata, spectrum SHA-256 digests, session, molecule, provenance) between two sandboxed .ferric or .ferric-template archives.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path_a": {
                        "type": "string",
                        "description": "Sandboxed path to the baseline project archive."
                    },
                    "path_b": {
                        "type": "string",
                        "description": "Sandboxed path to the comparison project archive."
                    }
                },
                "required": ["path_a", "path_b"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Diff Two FERRIC Projects".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "project_export_share_link".to_string(),
            description: "Encode a sanitized blind-review snapshot of a sandboxed .ferric project as a zero-server #p=v1: URL fragment (never fetches base_url; rejects fragments > 64 KiB).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Sandboxed path to the .ferric or .ferric-template archive."
                    },
                    "base_url": {
                        "type": "string",
                        "description": "Optional base URL prefix to prepend before the #p=v1: fragment (never fetched)."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Export Zero-Server Share Link".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "project_create".to_string(),
            description: "Create a new sandboxed .ferric or .ferric-template project file, optionally seeded from a built-in starting point (requires ReadWrite mode; create-only unless overwrite=true).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Sandboxed destination path for the new project archive."
                    },
                    "starter_id": {
                        "type": "string",
                        "description": "Optional built-in starting-point ID from project_list_starters."
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional human-readable project title."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto-hybrid", "embedded", "linked", "compact"],
                        "description": "Optional project storage mode override."
                    },
                    "template": {
                        "type": "boolean",
                        "default": false,
                        "description": "Create a .ferric-template archive instead of a regular project."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Explicitly allow replacing an existing file at output_path (default: false; create-only)."
                    }
                },
                "required": ["output_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Create FERRIC Project Archive".to_string(),
                read_only_hint: false,
                destructive_hint: true,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "project_sanitize".to_string(),
            description: "Write a sanitized copy of a sandboxed .ferric archive for public deposit or double-blind peer review (requires ReadWrite mode; create-only unless overwrite=true).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "input_path": {
                        "type": "string",
                        "description": "Sandboxed source .ferric or .ferric-template path."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Sandboxed destination path for the sanitized copy."
                    },
                    "blind_review": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, defaults strip_authors and strip_timestamps to true in addition to paths and private notes."
                    },
                    "strip_absolute_paths": {
                        "type": "boolean",
                        "default": true,
                        "description": "Scrub host absolute directory paths from hints, descriptions, and provenance."
                    },
                    "strip_private_notes": {
                        "type": "boolean",
                        "default": true,
                        "description": "Remove private notes, warnings, and free-text comments."
                    },
                    "strip_authors": {
                        "type": "boolean",
                        "description": "Clear author names and provenance actor fields (defaults to blind_review)."
                    },
                    "strip_timestamps": {
                        "type": "boolean",
                        "description": "Clear creation, update, and provenance timestamps (defaults to blind_review)."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Explicitly allow replacing an existing file at output_path (default: false; create-only)."
                    }
                },
                "required": ["input_path", "output_path"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Sanitize FERRIC Project Archive".to_string(),
                read_only_hint: false,
                destructive_hint: true,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "protein_plan_starting_point".to_string(),
            description: "Predict the NMR assignment regime, Uversky (2000) charge-hydropathy disorder diagnostics, virtual peak counts (HSQC/CON/Methyl), anchor seeds, and prioritized Day-1 experiments from an inline sequence or sandboxed single-entry FASTA file (read-only, zero host paths).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Inline single-letter amino-acid sequence (mutually exclusive with fasta_path)."
                    },
                    "fasta_path": {
                        "type": "string",
                        "description": "Sandboxed workspace path to a single-entry FASTA file (mutually exclusive with sequence)."
                    },
                    "protein_name": {
                        "type": "string",
                        "description": "Optional display label for the protein."
                    },
                    "ph": {
                        "type": "number",
                        "description": "Sample pH in [0.0, 14.0] (default: 6.5)."
                    },
                    "temp_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "ionic_strength_m": {
                        "type": "number",
                        "description": "Ionic strength in Molar >= 0.0 (default: 0.15)."
                    },
                    "field_mhz": {
                        "type": "number",
                        "description": "1H Larmor frequency in MHz (default: 600.0)."
                    },
                    "labeling": {
                        "type": "string",
                        "enum": ["uniform", "perdeuterated", "methyl-ilvmat", "c13-idp"],
                        "description": "Isotopic labeling scheme (default: uniform)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Plan Protein NMR Starting Point".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "ensemble_bme_reweight".to_string(),
            description: "Run Bayesian / Maximum-Entropy (BME) multi-conformer ensemble reweighting on inline experimental observables or a built-in 2-state noise-free synthetic IDP ensemble demo, with optional L-curve theta selection and K-fold cross-validation (read-only).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "demo": {
                        "type": "boolean",
                        "description": "Use the built-in 2-state noise-free synthetic IDP ensemble demo (consistency check; mutually exclusive with observables)."
                    },
                    "observables": {
                        "type": "array",
                        "description": "Inline array of BmeObservable objects ({id, kind, exp_value, exp_sigma, conformer_preds}).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "kind": {
                                    "type": "string",
                                    "enum": ["ChemicalShift", "Pre", "Rdc", "JCoupling3", "HydrodynamicRadius"]
                                },
                                "exp_value": { "type": "number" },
                                "exp_sigma": { "type": "number" },
                                "conformer_preds": {
                                    "type": "array",
                                    "items": { "type": "number" }
                                }
                            },
                            "required": ["id", "kind", "exp_value", "exp_sigma", "conformer_preds"]
                        }
                    },
                    "prior_weights": {
                        "type": "array",
                        "items": { "type": "number" },
                        "description": "Optional non-negative prior conformer weights (normalized internally)."
                    },
                    "theta": {
                        "type": "number",
                        "description": "Prior regularization scale theta > 0 (default: 1.0)."
                    },
                    "lcurve": {
                        "type": "boolean",
                        "description": "Run automated logarithmic theta L-curve elbow selection (default: false)."
                    },
                    "theta_grid": {
                        "type": "array",
                        "items": { "type": "number" },
                        "description": "Optional positive theta values for the L-curve sweep."
                    },
                    "cv_folds": {
                        "type": "integer",
                        "description": "Optional K-fold held-out cross-validation count (K >= 2)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "BME Ensemble Reweighting".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "predict_protein_coil_shifts".to_string(),
            description: "Predict POTENCI sequence-dependent random-coil backbone chemical shifts (hn, n15, ca, cb, c, ha) with i+/-2 neighbor, Henderson-Hasselbalch pH, Debye-Huckel ionic-strength, and temperature corrections. N-terminal hn/n15 are null.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Single-letter standard amino-acid sequence."
                    },
                    "ph": {
                        "type": "number",
                        "description": "Sample pH in [0.0, 14.0] (default: 6.5)."
                    },
                    "temp_k": {
                        "type": "number",
                        "description": "Sample temperature in Kelvin (default: 298.15)."
                    },
                    "ionic_strength_m": {
                        "type": "number",
                        "description": "Ionic strength in Molar >= 0.0 (default: 0.15)."
                    }
                },
                "required": ["sequence"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Predict POTENCI Random-Coil Shifts".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "elucidate_structure_loop".to_string(),
            description: "Run one closed-loop small-molecule structure elucidation (CASE) iteration (validate with pentavalent nitro normalization -> simulate -> score -> rank -> Shannon MI 2D experiment suggestions). Supports built-in synthetic demo ('demo: true') or inline candidates and observed 1H/13C/2D peaks (read-only, zero host paths).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "demo": {
                        "type": "boolean",
                        "description": "Run built-in synthetic demonstration (C4H8O2 constitutional isomers; mutually exclusive with candidates/observed)."
                    },
                    "candidates": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Inline candidate SMILES strings (1..=64)."
                    },
                    "observed": {
                        "type": "object",
                        "description": "Observed 1D/2D peak lists (omit or null = unacquired; [] = acquired empty).",
                        "properties": {
                            "h1_ppm": { "type": "array", "items": { "type": "number" } },
                            "c13_ppm": { "type": "array", "items": { "type": "number" } },
                            "h1_peaks": {
                                "type": "array",
                                "description": "Rich 1H peaks (mutually exclusive with h1_ppm).",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "shift_ppm": { "type": "number" },
                                        "integral": { "type": "number" },
                                        "multiplicity": { "type": "string" },
                                        "j_hz": { "type": "array", "items": { "type": "number" } }
                                    },
                                    "required": ["shift_ppm"]
                                }
                            },
                            "c13_peaks": {
                                "type": "array",
                                "description": "Rich 13C/DEPT peaks (mutually exclusive with c13_ppm; takes precedence over hsqc[*].carbon_type).",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "shift_ppm": { "type": "number" },
                                        "carbon_type": { "type": "string", "enum": ["C", "CH", "CH2", "CH3"] }
                                    },
                                    "required": ["shift_ppm"]
                                }
                            },
                            "hsqc": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "f2_ppm": { "type": "number" },
                                        "f1_ppm": { "type": "number" },
                                        "carbon_type": { "type": "string", "enum": ["CH", "CH2", "CH3"] }
                                    },
                                    "required": ["f2_ppm", "f1_ppm"]
                                }
                            },
                            "hmbc": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "f2_ppm": { "type": "number" },
                                        "f1_ppm": { "type": "number" }
                                    },
                                    "required": ["f2_ppm", "f1_ppm"]
                                }
                            },
                            "cosy": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "f2_ppm": { "type": "number" },
                                        "f1_ppm": { "type": "number" }
                                    },
                                    "required": ["f2_ppm", "f1_ppm"]
                                }
                            },
                            "noesy": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "f2_ppm": { "type": "number" },
                                        "f1_ppm": { "type": "number" }
                                    },
                                    "required": ["f2_ppm", "f1_ppm"]
                                }
                            },
                            "roesy": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "f2_ppm": { "type": "number" },
                                        "f1_ppm": { "type": "number" }
                                    },
                                    "required": ["f2_ppm", "f1_ppm"]
                                }
                            }
                        }
                    },
                    "acquired_experiments": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["1H", "13C", "HSQC", "HMBC", "COSY", "NOESY", "ROESY"]
                        },
                        "description": "Optional experiment names to mark as already acquired."
                    },
                    "formula": {
                        "type": "string",
                        "description": "Optional molecular formula constraint (e.g. C4H8O2)."
                    },
                    "solvent": {
                        "type": "string",
                        "description": "Optional simulation solvent (default: CDCl3)."
                    },
                    "mhz": {
                        "type": "number",
                        "description": "Optional 1H spectrometer frequency in MHz (default: 400.0; metadata only, ppm shifts are field-independent)."
                    },
                    "exact_mass_da": {
                        "type": "number",
                        "description": "Optional monoisotopic exact-mass filter in Da."
                    },
                    "exact_mass_tol_da": {
                        "type": "number",
                        "description": "Optional exact-mass tolerance in Da (default: 0.005)."
                    },
                    "require_neutral": {
                        "type": "boolean",
                        "description": "Require net formal charge == 0 (default: false)."
                    },
                    "beta": {
                        "type": "number",
                        "description": "Optional softmax inverse temperature > 0 (default: 0.47, dev-calibrated)."
                    },
                    "expand_isomers": {
                        "type": "boolean",
                        "description": "Expand seeds into exact-formula regioisomers before ranking (default: false)."
                    },
                    "max_expanded": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 256,
                        "description": "Maximum unique canonical candidates returned when expand_isomers=true (default: 64)."
                    },
                    "max_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2,
                        "description": "Maximum BFS move depth when expand_isomers=true (default: 1)."
                    },
                    "allow_ring_shifts": {
                        "type": "boolean",
                        "description": "Allow ring-position substituent shifts during expansion (default: true)."
                    },
                    "allow_linker_reversals": {
                        "type": "boolean",
                        "description": "Allow directed linker reversals during expansion (default: true)."
                    },
                    "allow_fg_swaps": {
                        "type": "boolean",
                        "description": "Allow isomeric functional-group swaps during expansion (default: true)."
                    }
                },
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Run Structure Elucidation (CASE) Loop".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "predict_heteronucleus_shifts".to_string(),
            description: "Predict 19F, 31P, 11B, and 29Si NMR chemical shifts, characteristic J-couplings, and calibrated Student-t5 ±σ uncertainties using embedded NMRexp GNN ensembles (with honest literature-rule fallback) from an inline SMILES string (read-only, zero host paths).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Inline small-molecule SMILES string."
                    },
                    "nucleus": {
                        "type": "string",
                        "enum": ["19F", "31P", "11B", "29Si", "all"],
                        "description": "Target heteronucleus filter (default: all)."
                    },
                    "solvent": {
                        "type": "string",
                        "description": "Optional NMR solvent conditioning (default: CDCl3; unknown names rejected)."
                    },
                    "predictor": {
                        "type": "string",
                        "enum": ["gnn", "rule"],
                        "description": "Prediction engine (default: gnn; rule selects literature-rule-v1)."
                    }
                },
                "required": ["smiles"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Predict Heteronucleus NMR Shifts".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "conformer_dp4_score".to_string(),
            description: "Compute DP4 (Smith & Goodman 2010) or DP4+ (Grimblat et al. 2015) Bayesian stereoisomer posteriors from candidate 1H/13C shift lists (flat or Boltzmann-weighted conformers with energies at temp_k), guaranteed to sum to 1.0 ± 1e-12 (read-only, fail-closed).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "description": "Candidate stereoisomers with either flat h1_shifts_ppm/c13_shifts_ppm or Boltzmann-weighted conformers ([{energy_kcal_mol, h1_shifts_ppm, c13_shifts_ppm}]).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "h1_shifts_ppm": { "type": "array", "items": { "type": "number" } },
                                "c13_shifts_ppm": { "type": "array", "items": { "type": "number" } },
                                "conformers": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "energy_kcal_mol": { "type": "number" },
                                            "h1_shifts_ppm": { "type": "array", "items": { "type": "number" } },
                                            "c13_shifts_ppm": { "type": "array", "items": { "type": "number" } }
                                        },
                                        "required": ["energy_kcal_mol"]
                                    }
                                }
                            },
                            "required": ["id"]
                        }
                    },
                    "exp_h1": {
                        "type": "array",
                        "items": { "type": "number" },
                        "description": "Experimental 1H chemical shifts (ppm)."
                    },
                    "exp_c13": {
                        "type": "array",
                        "items": { "type": "number" },
                        "description": "Experimental 13C chemical shifts (ppm)."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["dp4", "dp4plus"],
                        "description": "Probability scoring mode (default: dp4)."
                    },
                    "temp_k": {
                        "type": "number",
                        "description": "Temperature in Kelvin for Boltzmann conformer averaging (default: 298.15)."
                    }
                },
                "required": ["candidates"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Score Stereoisomers with DP4 / DP4+".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "generate_structures".to_string(),
            description: "Generate constitutional isomers directly from a molecular formula and optional DEPT/HSQC/COSY/HMBC/fragment constraints (clean-room Stage 1 exhaustive, Stage 2 constraint-propagating, Stage 3 Faulon 1996 guided SA; read-only, zero host paths).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "formula": { "type": "string", "description": "Molecular formula (e.g. C4H8O, C8H8O3)." },
                    "constraints": { "type": "object", "description": "Optional StructureGenConstraints JSON." },
                    "mode": { "type": "string", "enum": ["auto", "exhaustive", "guided"] },
                    "seed": { "type": "integer", "description": "Deterministic PRNG seed (default: 42)." },
                    "max_candidates": { "type": "integer", "minimum": 1, "maximum": 5000 },
                    "max_nodes": { "type": "integer", "minimum": 1 },
                    "max_time_ms": { "type": "integer", "minimum": 1 },
                    "max_hmbc_violations": { "type": "integer", "minimum": 0 },
                    "max_cosy_violations": { "type": "integer", "minimum": 0 },
                    "exclude_strained_cages": { "type": "boolean" }
                },
                "required": ["formula"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Generate De Novo Constitutional Isomers".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
        McpToolDescriptor {
            name: "generate_3d_conformers".to_string(),
            description: "Generate a deterministic, deduplicated, UFF-minimized 3D conformer ensemble from an inline SMILES string with Boltzmann weights and effective sample size N_eff (pure Rust, read-only, zero host paths).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Inline small-molecule SMILES string."
                    },
                    "n_conformers": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "description": "Target number of deduplicated conformers (default: 8)."
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Deterministic PRNG seed (default: 42)."
                    },
                    "temperature_k": {
                        "type": "number",
                        "description": "Temperature in Kelvin for Boltzmann weights (default: 298.15)."
                    },
                    "rmsd_threshold_a": {
                        "type": "number",
                        "description": "Heavy-atom Kabsch RMSD pruning threshold in Angstrom (default: 0.35)."
                    },
                    "energy_window_kcal_mol": {
                        "type": "number",
                        "description": "Energy window above lowest conformer in kcal/mol (default: 5.0)."
                    },
                    "include_sdf": {
                        "type": "boolean",
                        "description": "Include V2000 SDF block per conformer (default: false)."
                    },
                    "include_xyz": {
                        "type": "boolean",
                        "description": "Include XYZ block per conformer (default: false)."
                    }
                },
                "required": ["smiles"],
                "additionalProperties": false
            }),
            annotations: McpToolAnnotations {
                title: "Generate 3D Conformer Ensemble".to_string(),
                read_only_hint: true,
                destructive_hint: false,
                idempotent_hint: true,
                open_world_hint: false,
            },
        },
    ]
}

fn require_params_object(
    params: Option<Value>,
    method: &str,
) -> Result<Map<String, Value>, JsonRpcError> {
    match params {
        Some(Value::Object(m)) => Ok(m),
        _ => Err(JsonRpcError {
            code: ERR_INVALID_PARAMS,
            message: format!("{method} requires a JSON object in 'params'"),
            data: None,
        }),
    }
}

fn require_params_object_or_empty(
    params: Option<Value>,
    method: &str,
) -> Result<Map<String, Value>, JsonRpcError> {
    match params {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(m)) => Ok(m),
        Some(_) => Err(JsonRpcError {
            code: ERR_INVALID_PARAMS,
            message: format!("{method} 'params' must be a JSON object when provided"),
            data: None,
        }),
    }
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s.is_char_boundary(prefix.len()) {
        let (head, tail) = s.split_at(prefix.len());
        if head.eq_ignore_ascii_case(prefix) {
            return Some(tail);
        }
    }
    None
}

fn collect_sandboxed_resource_files(
    canon_root: &Path,
    dir: &Path,
    out: &mut Vec<String>,
    depth: usize,
    max_files: usize,
) {
    if depth > 4 || out.len() >= max_files {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|d| d.path())).collect();
    paths.sort();

    for p in paths {
        if out.len() >= max_files {
            break;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || is_forbidden_credential_segment(name) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_sandboxed_resource_files(canon_root, &p, out, depth + 1, max_files);
        } else if meta.is_file() {
            let low = name.to_ascii_lowercase();
            if low.ends_with(".str")
                || low.ends_with(".nef")
                || low.ends_with(".tsv")
                || low.ends_with(".fasta")
                || low.ends_with(".fa")
            {
                if let Ok(canon_file) = fs::canonicalize(&p) {
                    if canon_file.starts_with(canon_root) {
                        if let Ok(rel) = canon_file.strip_prefix(canon_root) {
                            out.push(path_to_forward_slashes(rel));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod reaction_mcp_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static MCP_RXN_CTR: AtomicU64 = AtomicU64::new(0);

    fn temp_workspace(prefix: &str) -> (PathBuf, PathBuf) {
        let n = MCP_RXN_CTR.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), n));
        let ws = base.join("ws");
        let outside = base.join("outside");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&outside).unwrap();
        (ws, outside)
    }

    fn call_tool(server: &mut McpServer, name: &str, args: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        });
        let raw = handle_mcp_json_request(server, &req.to_string()).expect("rpc response");
        serde_json::from_str(&raw).expect("valid json")
    }

    fn write_sample_csv(path: &Path) {
        let cfg = SyntheticReactionConfig {
            n_timepoints: 8,
            duration_s: 480.0,
            n_points_ppm: 192,
            noise_sigma: 0.001,
            ..SyntheticReactionConfig::default()
        };
        let (series, _) = synthesize_five_component_reaction(&cfg, 3.0e-3, 1.0e-3);
        let mut csv = String::from("ppm");
        for pt in &series.points {
            csv.push_str(&format!(",{:.1}s", pt.time_s));
        }
        csv.push('\n');
        let n_bins = series.points[0].spectrum.real.len();
        for i in 0..n_bins {
            csv.push_str(&format!("{:.5}", series.points[0].spectrum.ppm_at(i)));
            for pt in &series.points {
                csv.push_str(&format!(",{:.6}", pt.spectrum.real[i]));
            }
            csv.push('\n');
        }
        fs::write(path, csv).unwrap();
    }

    #[test]
    fn test_reaction_tools_listed_read_only() {
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());
        let raw = handle_mcp_json_request(
            &mut server,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap();
        let val: Value = serde_json::from_str(&raw).unwrap();
        let tools = val["result"]["tools"].as_array().unwrap();
        for name in [
            "reaction_detect_drift",
            "reaction_fit_kinetics",
            "reaction_mcr_als",
        ] {
            let desc = tools
                .iter()
                .find(|t| t["name"] == name)
                .unwrap_or_else(|| panic!("missing tool {name}"));
            assert_eq!(desc["annotations"]["readOnlyHint"], true);
            assert_eq!(desc["annotations"]["destructiveHint"], false);
        }
    }

    #[test]
    fn test_reaction_tools_demo_happy_paths() {
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());

        let drift_res = call_tool(
            &mut server,
            "reaction_detect_drift",
            json!({ "demo": true, "fdr": 0.05 }),
        );
        assert_ne!(drift_res["result"]["isError"], true, "{drift_res}");
        assert_eq!(
            drift_res["result"]["structuredContent"]["report"]["is_reacting"],
            true
        );

        let fit_res = call_tool(
            &mut server,
            "reaction_fit_kinetics",
            json!({ "demo": true, "model": "auto" }),
        );
        assert_ne!(fit_res["result"]["isError"], true, "{fit_res}");
        assert!(
            fit_res["result"]["structuredContent"]["best_fit"]["r_squared"]
                .as_f64()
                .unwrap()
                > 0.90
        );

        let mcr_res = call_tool(
            &mut server,
            "reaction_mcr_als",
            json!({ "demo": true, "rank": 4, "ppm_lo": 2.0, "ppm_hi": 8.0 }),
        );
        assert_ne!(mcr_res["result"]["isError"], true, "{mcr_res}");
        assert_eq!(mcr_res["result"]["structuredContent"]["result"]["rank"], 4);
    }

    #[test]
    fn test_reaction_tools_sandboxed_file_and_escape_rejection() {
        let (ws, outside) = temp_workspace("mcp_rxn_sb");
        let csv_in_ws = ws.join("rxn.csv");
        let csv_outside = outside.join("secret.csv");
        write_sample_csv(&csv_in_ws);
        write_sample_csv(&csv_outside);

        let policy = McpSecurityPolicy::read_only([&ws]).unwrap();
        let mut server = McpServer::new(policy);

        // Allowed sandboxed file
        let ok_drift = call_tool(
            &mut server,
            "reaction_detect_drift",
            json!({ "path": "rxn.csv", "ref_ppm": 0.0 }),
        );
        assert_ne!(ok_drift["result"]["isError"], true, "{ok_drift}");

        let ok_fit = call_tool(
            &mut server,
            "reaction_fit_kinetics",
            json!({ "path": "rxn.csv", "model": "first", "ref_ppm": 0.0 }),
        );
        assert_ne!(ok_fit["result"]["isError"], true, "{ok_fit}");

        let ok_mcr = call_tool(
            &mut server,
            "reaction_mcr_als",
            json!({ "path": "rxn.csv", "rank": 3 }),
        );
        assert_ne!(ok_mcr["result"]["isError"], true, "{ok_mcr}");

        // Escape via parent traversal rejected
        let esc = call_tool(
            &mut server,
            "reaction_detect_drift",
            json!({ "path": "../outside/secret.csv" }),
        );
        assert_eq!(esc["result"]["isError"], true, "{esc}");
        assert_eq!(
            esc["result"]["structuredContent"]["error"]["code"],
            ERR_SECURITY_VIOLATION
        );

        // Absolute path outside root rejected
        let abs_esc = call_tool(
            &mut server,
            "reaction_mcr_als",
            json!({ "path": csv_outside.to_str().unwrap() }),
        );
        assert_eq!(abs_esc["result"]["isError"], true, "{abs_esc}");
        assert_eq!(
            abs_esc["result"]["structuredContent"]["error"]["code"],
            ERR_SECURITY_VIOLATION
        );

        // Conflicting / missing / invalid arguments rejected cleanly
        assert_eq!(
            call_tool(&mut server, "reaction_detect_drift", json!({}))["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "reaction_detect_drift",
                json!({ "demo": true, "path": "rxn.csv" })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "reaction_detect_drift",
                json!({ "demo": true, "fdr": 2.0 })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "reaction_fit_kinetics",
                json!({ "demo": true, "model": "bogus" })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "reaction_mcr_als",
                json!({ "demo": true, "rank": 0 })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "reaction_mcr_als",
                json!({ "demo": true, "ppm_lo": 8.0, "ppm_hi": 2.0 })
            )["result"]["isError"],
            true
        );

        let _ = fs::remove_dir_all(ws.parent().unwrap());
    }

    #[test]
    fn test_reaction_directory_sandbox_and_size_caps() {
        let (ws, outside) = temp_workspace("mcp_rxn_dir_sb");
        let rxn_ok = ws.join("rxn_ok");
        fs::create_dir_all(&rxn_ok).unwrap();
        write_sample_csv(&rxn_ok.join("series.csv"));

        let policy = McpSecurityPolicy::read_only([&ws]).unwrap();
        let mut server = McpServer::new(policy);

        // Valid sandboxed directory of CSV text file succeeds via bounded reader
        let ok_dir = call_tool(
            &mut server,
            "reaction_detect_drift",
            json!({ "path": "rxn_ok", "ref_ppm": 0.0 }),
        );
        assert_ne!(ok_dir["result"]["isError"], true, "{ok_dir}");

        // Oversize child file inside directory rejected with file_too_large
        let rxn_big = ws.join("rxn_big");
        fs::create_dir_all(&rxn_big).unwrap();
        let big_file = fs::File::create(rxn_big.join("big.csv")).unwrap();
        big_file.set_len(17 * 1024 * 1024).unwrap();
        drop(big_file);

        let big_res = call_tool(
            &mut server,
            "reaction_detect_drift",
            json!({ "path": "rxn_big" }),
        );
        assert_eq!(big_res["result"]["isError"], true, "{big_res}");
        assert_eq!(
            big_res["result"]["structuredContent"]["error"]["kind"],
            "file_too_large"
        );
        let big_msg = big_res["result"]["structuredContent"]["error"]["message"]
            .as_str()
            .unwrap_or("");
        assert!(
            !big_msg.contains(&ws.to_string_lossy().to_string()),
            "host path leaked in error: {big_msg}"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // Child symlink escape (ws/rxn/a.csv -> outside/secret.csv)
            let outside_secret = outside.join("secret.csv");
            write_sample_csv(&outside_secret);
            let rxn_sym = ws.join("rxn");
            fs::create_dir_all(&rxn_sym).unwrap();
            symlink(&outside_secret, rxn_sym.join("a.csv")).unwrap();

            let sym_res = call_tool(
                &mut server,
                "reaction_detect_drift",
                json!({ "path": "rxn" }),
            );
            assert_eq!(sym_res["result"]["isError"], true, "{sym_res}");
            assert_eq!(
                sym_res["result"]["structuredContent"]["error"]["kind"],
                "symlink_escape"
            );
            let sym_msg = sym_res["result"]["structuredContent"]["error"]["message"]
                .as_str()
                .unwrap_or("");
            assert!(
                !sym_msg.contains(&outside.to_string_lossy().to_string()),
                "host path leaked in error: {sym_msg}"
            );

            // Symlinked numbered experiment directory (ws/rxn_num/1 -> outside/exp1)
            let outside_exp = outside.join("exp1");
            fs::create_dir_all(&outside_exp).unwrap();
            let rxn_num = ws.join("rxn_num");
            fs::create_dir_all(&rxn_num).unwrap();
            symlink(&outside_exp, rxn_num.join("1")).unwrap();

            let sym_dir_res = call_tool(
                &mut server,
                "reaction_detect_drift",
                json!({ "path": "rxn_num" }),
            );
            assert_eq!(sym_dir_res["result"]["isError"], true, "{sym_dir_res}");
            assert_eq!(
                sym_dir_res["result"]["structuredContent"]["error"]["kind"],
                "symlink_escape"
            );
        }

        let _ = fs::remove_dir_all(ws.parent().unwrap());
    }

    #[test]
    fn test_reaction_fit_kinetics_concentration_unit() {
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());

        let au_res = call_tool(
            &mut server,
            "reaction_fit_kinetics",
            json!({ "demo": true, "model": "first" }),
        );
        assert_ne!(au_res["result"]["isError"], true, "{au_res}");
        assert_eq!(
            au_res["result"]["structuredContent"]["trajectories"]["concentration_unit"],
            "a.u."
        );

        let mm_res = call_tool(
            &mut server,
            "reaction_fit_kinetics",
            json!({ "demo": true, "model": "first", "ref_conc": 2.5 }),
        );
        assert_ne!(mm_res["result"]["isError"], true, "{mm_res}");
        assert_eq!(
            mm_res["result"]["structuredContent"]["trajectories"]["concentration_unit"],
            "mM"
        );
    }

    #[test]
    fn test_zz_exchange_mcp_surfaces_warnings_and_eta_assumption() {
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());
        // Include unitless t_mix > 10 to verify X2 parser warning propagates through MCP.
        let mut rows = vec!["residue,t_mix,I_AA,I_BB,I_AB,I_BA,sigma".to_string()];
        for &(t, aa, bb, ab, ba) in &[
            (0.02, 0.72, 0.24, 0.015, 0.015),
            (0.08, 0.61, 0.20, 0.050, 0.048),
            (0.20, 0.45, 0.15, 0.090, 0.088),
            (0.45, 0.26, 0.09, 0.105, 0.102),
            (0.90, 0.10, 0.04, 0.068, 0.065),
            (12.0, 0.001, 0.001, 0.001, 0.001),
        ] {
            rows.push(format!("G1,{t},{aa},{bb},{ab},{ba},0.002"));
        }
        let res = call_tool(
            &mut server,
            "zz_exchange_fit",
            json!({
                "table_text": rows.join("\n"),
                "eta_mode": "shared-r1",
                "mc_replicates": 0
            }),
        );
        assert_ne!(res["result"]["isError"], true, "{res}");
        let sc = &res["result"]["structuredContent"];
        assert!(sc["eta_assumption"].as_str().unwrap().contains("shared_r1"));
        assert!(sc["parser_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().unwrap_or("").contains("unitless mixing-time")));
        assert!(sc["results"][0]["eta_assumption"]
            .as_str()
            .unwrap()
            .contains("shared_r1"));
    }

    #[test]
    fn test_zz_exchange_mcp_z4_strict_validation_and_z5_partial_failure() {
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());
        let good_table = "\
residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma
G1,0.02,0.72,0.24,0.015,0.015,0.002
G1,0.08,0.61,0.20,0.050,0.048,0.002
G1,0.20,0.45,0.15,0.090,0.088,0.002
G1,0.45,0.26,0.09,0.105,0.102,0.002
G1,0.90,0.10,0.04,0.068,0.065,0.002
G1,1.30,0.05,0.02,0.042,0.040,0.002
";
        let bad_cases = vec![
            json!({ "table_text": good_table, "eta_mode": "fixed-ratio", "eta_ratio": 1.0, "eta_ratio_sd": "0.1" }),
            json!({ "table_text": good_table, "eta_mode": 5 }),
            json!({ "table_text": good_table, "mc_replicates": -4 }),
            json!({ "table_text": good_table, "known_pb_over_pa": -1.0 }),
            json!({ "table_text": good_table, "eta_ratio": 1.0 }),
            json!({ "table_text": good_table, "unknown_key": true }),
            json!({ "table_text": good_table, "path": "foo.csv" }),
        ];
        for case in bad_cases {
            let res = call_tool(&mut server, "zz_exchange_fit", case.clone());
            assert_eq!(
                res["result"]["isError"], true,
                "expected error for {case}: {res}"
            );
            assert_eq!(
                res["result"]["structuredContent"]["error"]["kind"], "invalid_arguments",
                "expected invalid_arguments for {case}: {res}"
            );
        }

        // Miloushev top-level eta_assumption reports composite_ratio.
        let m_res = call_tool(
            &mut server,
            "zz_exchange_fit",
            json!({
                "table_text": good_table,
                "model": "miloushev",
                "mc_replicates": 0
            }),
        );
        assert_ne!(m_res["result"]["isError"], true, "{m_res}");
        assert_eq!(
            m_res["result"]["structuredContent"]["eta_assumption"],
            "composite_ratio(eta cancels identically)"
        );

        // Z5: One bad residue (too few delays) must not abort valid residues.
        let mixed = format!("{good_table}G2,0.05,0.70,0.25,0.02,0.02,0.002\n");
        let z5 = call_tool(
            &mut server,
            "zz_exchange_fit",
            json!({
                "table_text": mixed,
                "mc_replicates": 0
            }),
        );
        assert_ne!(z5["result"]["isError"], true, "{z5}");
        let sc = &z5["result"]["structuredContent"];
        assert_eq!(sc["results"].as_array().unwrap().len(), 1);
        assert_eq!(sc["results"][0]["residue"], "G1");
        assert_eq!(sc["errors"].as_array().unwrap().len(), 1);
        assert_eq!(sc["errors"][0]["residue"], "G2");

        // Z3: global rejects unsupported model and out-of-range alpha, and warns on trosy.
        let g_bad_model = call_tool(
            &mut server,
            "zz_exchange_global",
            json!({ "table_text": good_table, "model": "miloushev" }),
        );
        assert_eq!(g_bad_model["result"]["isError"], true);
        let g_bad_alpha = call_tool(
            &mut server,
            "zz_exchange_global",
            json!({ "table_text": good_table, "alpha": 1.5 }),
        );
        assert_eq!(g_bad_alpha["result"]["isError"], true);

        // Y6: Reject silently ignored options and filter multi-residue tables by 'residue'.
        let multi_table = format!(
            "{good_table}\
L10,0.02,0.72,0.24,0.015,0.015,0.002
L10,0.08,0.61,0.20,0.050,0.048,0.002
L10,0.20,0.45,0.15,0.090,0.088,0.002
L10,0.45,0.26,0.09,0.105,0.102,0.002
L10,0.90,0.10,0.04,0.068,0.065,0.002
L10,1.30,0.05,0.02,0.042,0.040,0.002
"
        );
        assert_eq!(
            call_tool(
                &mut server,
                "zz_exchange_fit",
                json!({ "table_text": multi_table, "model": "two-state", "known_pb_over_pa": 0.5 })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "zz_exchange_fit",
                json!({ "table_text": multi_table, "model": "two-state", "per_state": true })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "zz_exchange_global",
                json!({ "table_text": multi_table, "per_state": true })
            )["result"]["isError"],
            true
        );
        assert_eq!(
            call_tool(
                &mut server,
                "zz_exchange_global",
                json!({ "table_text": multi_table, "known_pb_over_pa": 0.5 })
            )["result"]["isError"],
            true
        );
        // Filter multi-residue fit strictly to G1.
        let filt = call_tool(
            &mut server,
            "zz_exchange_fit",
            json!({ "table_text": multi_table, "residue": "G1", "mc_replicates": 0 }),
        );
        assert_ne!(filt["result"]["isError"], true, "{filt}");
        assert_eq!(
            filt["result"]["structuredContent"]["results"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            filt["result"]["structuredContent"]["results"][0]["residue"],
            "G1"
        );
        // Missing residue in global filter fails explicitly.
        let g_miss = call_tool(
            &mut server,
            "zz_exchange_global",
            json!({ "table_text": multi_table, "residue": "G1,NOPE,L10" }),
        );
        assert_eq!(g_miss["result"]["isError"], true);
    }

    #[test]
    fn test_zz_exchange_mcp_v3_miloushev_warnings_mirror() {
        use crate::zz_exchange::{predict_four_curve, TwoStateZzParams};
        let mut server = McpServer::new(McpSecurityPolicy::empty_read_only());
        // Symmetric degenerate case matching z7_miloushev_boundary_d hits the lower bound.
        let p = TwoStateZzParams {
            k_ab: 1.0,
            k_ba: 1.0,
            r1_a: 1.4,
            r1_b: 1.4,
            m_a0: 0.5,
            m_b0: 0.5,
            eta_a: 1.0,
            eta_b: 1.0,
        };
        let mut rows = vec!["residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma".to_string()];
        for &t in &[0.04, 0.08, 0.14, 0.22, 0.34, 0.50, 0.72, 1.0] {
            let v = predict_four_curve(&p, t);
            rows.push(format!(
                "SYM,{t:.3},{:.6},{:.6},{:.6},{:.6},0.002",
                v[0], v[1], v[2], v[3]
            ));
        }
        let res = call_tool(
            &mut server,
            "zz_exchange_fit",
            json!({
                "table_text": rows.join("\n"),
                "model": "miloushev",
                "mc_replicates": 0
            }),
        );
        assert_ne!(res["result"]["isError"], true, "{res}");
        let item = &res["result"]["structuredContent"]["results"][0];
        assert_eq!(item["d_at_lower_bound"], true, "{item}");
        assert!(item["d_upper_95_s_inv"].is_null());
        let top_w = item["warnings"]
            .as_array()
            .expect("V3: results[0].warnings");
        let inner_w = item["result"]["warnings"].as_array().unwrap();
        assert_eq!(top_w, inner_w);
        assert!(
            top_w
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("2*sqrt(P_lo95)")),
            "V2/V3: expected lower-bound 2*sqrt(P_lo95) warning, got {top_w:?}"
        );
    }
}
