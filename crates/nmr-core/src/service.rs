//! Self-hosted HTTP job API, background solver worker, and single-page browser dashboard.
//!
//! Provenance: Clean-room original implementation of `docs/specs/08-service.md` built
//! exclusively on the Rust standard library (`std::net::TcpListener`, `std::thread`,
//! `std::sync`) and `serde` / `serde_json` with zero external HTTP or runtime crates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::classify::{
    classify_nmr_entries, classify_nmr_workspace, extract_archive_virtual_entries_bounded,
    VirtualEntry, WorkspaceInventory,
};
use crate::evaluate::to_reference;
use crate::nef::{
    read_nef_str, write_nef_file, NefDihedralRestraint, NefDihedralRestraintList, NefDocument,
};
use crate::nmrstar::{read_star_str, Reference};
use crate::peaks::{read_peaks_str, Peak};
use crate::priors::{Priors, ATOMS};
use crate::report::{
    generate_quality_report_html, predict_csi_dihedrals, ReportInput, SecondaryStructureClass,
};
use crate::simulate::{simulate, SimConfig};
use crate::solver::{assign, AnnealConfig, ScoreConfig};
use crate::spinsystems::Tolerances;
use crate::torsion_db::sha256_hex;
use crate::workflow_dag::{
    compile_dag_manifest, dag_from_json, execute_dag_manifest_dry_run, execute_dag_manifest_real,
    manifest_to_json, validate_dag, verify_dag_manifest, DagArtifactCache, DagManifest,
    DagRunOptions, WorkflowDag, MAX_DAG_JSON_BYTES,
};

const EMBEDDED_UBIQUITIN_STAR: &str =
    include_str!("../../../data/fixtures/synthetic_ubiquitin.str");

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_DAG_RUN_HTTP_BODY_BYTES: usize = 4 * MAX_DAG_JSON_BYTES; // 4 MiB
const MAX_SERVICE_DAG_CACHE_BUCKETS: usize = 16;
const MAX_SERVICE_DAG_CACHE_ENTRIES: usize = 256;
const MAX_SERVICE_DAG_CACHE_BUCKET_BYTES: usize = 16 * 1024 * 1024; // 16 MiB per fingerprint bucket
const MAX_SERVICE_DAG_CACHE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB total across all buckets

/// Bounded HTTP DAG cache store tracking oldest-first insertion/access sequence (`S2`) and
/// running total bytes (`M1`) under a single mutex.
#[derive(Default)]
struct ServiceDagCacheStore {
    buckets: BTreeMap<String, DagArtifactCache>,
    order: BTreeMap<String, u64>,
    next_seq: u64,
    total_bytes: usize,
}

impl ServiceDagCacheStore {
    fn get_cloned(&mut self, fingerprint: &str) -> Option<DagArtifactCache> {
        let cloned = self.buckets.get(fingerprint).cloned()?;
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.order.insert(fingerprint.to_string(), seq);
        Some(cloned)
    }

    fn remove_bucket(&mut self, fingerprint: &str) {
        if let Some(old) = self.buckets.remove(fingerprint) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes());
        }
        self.order.remove(fingerprint);
    }

    fn insert_bounded(
        &mut self,
        fingerprint: String,
        mut cache: DagArtifactCache,
        max_buckets: usize,
        max_entries_per_bucket: usize,
        max_bucket_bytes: usize,
        max_total_bytes: usize,
    ) {
        cache.prune_to_limits(max_entries_per_bucket, max_bucket_bytes, &BTreeSet::new());
        if cache.is_empty() {
            // Never insert an empty bucket after pruning oversized entries.
            self.remove_bucket(&fingerprint);
            return;
        }
        let new_bytes = cache.approx_bytes();
        if new_bytes > max_bucket_bytes || new_bytes > max_total_bytes {
            // Never allow a single oversized bucket to evict valid smaller ones (`S2`).
            self.remove_bucket(&fingerprint);
            return;
        }
        self.remove_bucket(&fingerprint);
        if self.buckets.len() >= max_buckets
            || self.total_bytes.saturating_add(new_bytes) > max_total_bytes
        {
            let mut oldest_first: Vec<(u64, String)> = self
                .buckets
                .keys()
                .map(|k| (self.order.get(k).copied().unwrap_or(0), k.clone()))
                .collect();
            oldest_first.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_, victim) in oldest_first {
                if self.buckets.len() < max_buckets
                    && self.total_bytes.saturating_add(new_bytes) <= max_total_bytes
                {
                    break;
                }
                self.remove_bucket(&victim);
            }
        }
        if self.buckets.len() < max_buckets
            && self.total_bytes.saturating_add(new_bytes) <= max_total_bytes
        {
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            self.order.insert(fingerprint.clone(), seq);
            self.buckets.insert(fingerprint, cache);
            self.total_bytes = self.total_bytes.saturating_add(new_bytes);
        }
    }
}

/// Payload accepted by `POST /api/v1/jobs`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct JobSubmitRequest {
    #[serde(default)]
    pub project_name: Option<String>,
    /// Raw 1-letter sequence or FASTA text (`>header\nMQIFVK...`).
    #[serde(default)]
    pub sequence: Option<String>,
    /// Optional NMR-STAR text supplying the polymer sequence (and optional shifts).
    #[serde(default)]
    pub star_text: Option<String>,
    /// Optional NEF v1.1 text supplying `nef_molecular_system` and/or `nef_nmr_spectrum` peaks.
    #[serde(default)]
    pub nef_text: Option<String>,
    /// Optional TSV peak list (`experiment\tH\tN\tC\tsign...`).
    #[serde(default)]
    pub peaks_tsv: Option<String>,
    /// Number of simulated annealing replicas (defaults to 16).
    #[serde(default)]
    pub n_runs: Option<usize>,
    /// Annealing steps per spin system (defaults to 1500).
    #[serde(default)]
    pub steps_per_system: Option<usize>,
    /// Deterministic PRNG seed (defaults to 0).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Starting `Seq_ID` when `sequence` is provided as raw/FASTA text (defaults to 1).
    #[serde(default)]
    pub first_seq_id: Option<i32>,
}

/// Payload accepted by `POST /api/v1/inspect`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InspectRequest {
    /// Local directory, spectrum, or `.tar` / `.tar.gz` / `.tgz` archive path on the server host.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional workspace label when supplying in-memory `entries`.
    #[serde(default)]
    pub root_name: Option<String>,
    /// In-memory `VirtualEntry` headers (`wasm32` / browser drag-and-drop compatible).
    #[serde(default)]
    pub entries: Option<Vec<VirtualEntry>>,
}

/// Summary metrics computed for a completed assignment job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobMetrics {
    pub n_residues: usize,
    pub n_assignable: usize,
    pub n_peaks: usize,
    pub n_spin_systems: usize,
    pub n_assigned: usize,
    pub n_high_confidence: usize,
    pub mean_confidence: f64,
    pub solver_score: f64,
    pub elapsed_secs: f64,
}

/// Downloadable artifact URLs for a completed job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobArtifacts {
    pub shifts_star: String,
    pub result_nef: String,
    pub report_html: String,
}

/// Status record persisted to `<storage_dir>/<job_id>/status.json` and returned by `GET /api/v1/jobs/<id>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub project_name: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<JobMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<JobArtifacts>,
}

/// Payload accepted by `POST /api/v1/dag/run`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DagRunRequest {
    /// Compiled `ferric-dag-v1` manifest to verify and execute deterministically.
    #[serde(default)]
    pub manifest: Option<DagManifest>,
    /// Declarative `WorkflowDag` to validate, compile, and execute.
    #[serde(default)]
    pub dag: Option<WorkflowDag>,
    /// Optional inline NMR-STAR text for real `nmr-core` stage execution.
    #[serde(default)]
    pub star_text: Option<String>,
    /// Optional inline TSV peak list for real `nmr-core` stage execution.
    #[serde(default)]
    pub peaks_tsv: Option<String>,
    /// Optional inline NEF v1.1 text for real `nmr-core` stage execution.
    #[serde(default)]
    pub nef_text: Option<String>,
    /// Optional inline 1-letter / FASTA sequence for real stage execution.
    #[serde(default)]
    pub sequence: Option<String>,
    /// When `true`, runs deterministic dry-run after full manifest integrity verification.
    #[serde(default)]
    pub dry_run: bool,
    /// When `true` and no inline inputs are supplied, uses deterministic synthetic demo fixtures.
    #[serde(default)]
    pub use_demo_fixture: bool,
    /// Explicit opt-in allowing synthetic peak/2D spectrum simulation from reference shifts
    /// (defaults to `false`; stamps NEF, HTML, and trace with `[SIMULATION_DEMO: ...]`).
    #[serde(default)]
    pub allow_simulation_demo: bool,
    /// Deterministic PRNG seed (defaults to 0).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional bounded solver replica count (`1..=64`).
    #[serde(default)]
    pub max_runs: Option<usize>,
    /// Optional bounded solver steps per spin system (`100..=4000`).
    #[serde(default)]
    pub max_steps_per_system: Option<usize>,
}

struct SharedState {
    storage_dir: PathBuf,
    inspect_root: Option<PathBuf>,
    allowed_origins: Vec<String>,
    bound_port: u16,
    jobs: Mutex<BTreeMap<String, JobRecord>>,
    job_order: Mutex<Vec<String>>,
    job_tx: Mutex<Option<mpsc::Sender<String>>>,
    dag_caches: Mutex<ServiceDagCacheStore>,
    next_id: AtomicU64,
    shutdown: AtomicBool,
}

/// Security and sandbox configuration for `ServiceServer`.
#[derive(Clone, Debug, Default)]
pub struct ServiceOptions {
    /// Optional canonicalized root directory inside which `POST /api/v1/inspect` may inspect
    /// server-side paths. When `None` (the default), server-side `path` inspection over HTTP is
    /// disabled (`403 Forbidden`) and callers must upload `entries` or archive bytes (or use the
    /// local CLI `ferric inspect <path>`).
    pub inspect_root: Option<PathBuf>,
    /// Explicit cross-origin allow-list (e.g. `["http://localhost:5173"]`). Empty by default
    /// (strict same-origin only; `Access-Control-Allow-Origin: *` is never emitted).
    pub allowed_origins: Vec<String>,
}

/// Handle to a background `ServiceServer` instance bound on a local `SocketAddr`.
pub struct ServiceHandle {
    pub addr: SocketAddr,
    state: Arc<SharedState>,
    accept_thread: Option<JoinHandle<()>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl ServiceHandle {
    /// Bound socket address (useful when binding `"127.0.0.1:0"` in tests).
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Base `http://<ip>:<port>` URL string.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Signal clean shutdown, unblock the TCP accept loop, and join background threads.
    pub fn shutdown(&mut self) {
        if !self.state.shutdown.swap(true, Ordering::SeqCst) {
            // Close the worker job queue channel so the worker exits cleanly
            if let Ok(mut tx_guard) = self.state.job_tx.lock() {
                *tx_guard = None;
            }
            // Wake the blocking `TcpListener::accept()` call immediately
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        }
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServiceHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Self-hosted NMR assignment pipeline HTTP server.
pub struct ServiceServer;

impl ServiceServer {
    /// Start the HTTP server in the foreground with default security options (same-origin only,
    /// server-side `path` inspection disabled).
    pub fn start_server(bind_addr: &str, storage_dir: PathBuf) -> Result<(), String> {
        Self::start_server_with_options(bind_addr, storage_dir, ServiceOptions::default())
    }

    /// Start the HTTP server in the foreground with explicit `ServiceOptions`.
    pub fn start_server_with_options(
        bind_addr: &str,
        storage_dir: PathBuf,
        options: ServiceOptions,
    ) -> Result<(), String> {
        let mut handle = Self::spawn_background_with_options(bind_addr, storage_dir, options)?;
        if let Some(accept_join) = handle.accept_thread.take() {
            accept_join
                .join()
                .map_err(|_| "accept loop thread panicked".to_string())?;
        }
        Ok(())
    }

    /// Spawn the HTTP server + background solver worker on dedicated threads with default security options.
    pub fn spawn_background(
        bind_addr: &str,
        storage_dir: PathBuf,
    ) -> Result<ServiceHandle, String> {
        Self::spawn_background_with_options(bind_addr, storage_dir, ServiceOptions::default())
    }

    /// Spawn the HTTP server + background solver worker on dedicated threads with explicit `ServiceOptions`.
    pub fn spawn_background_with_options(
        bind_addr: &str,
        storage_dir: PathBuf,
        options: ServiceOptions,
    ) -> Result<ServiceHandle, String> {
        fs::create_dir_all(&storage_dir).map_err(|e| {
            format!(
                "failed to create service storage directory {}: {e}",
                storage_dir.display()
            )
        })?;

        let canon_inspect_root = match options.inspect_root {
            Some(ref raw_root) => {
                let canon = fs::canonicalize(raw_root).map_err(|e| {
                    format!(
                        "failed to canonicalize inspect_root {}: {e}",
                        raw_root.display()
                    )
                })?;
                if !canon.is_dir() {
                    return Err(format!(
                        "inspect_root {} must be an existing directory",
                        canon.display()
                    ));
                }
                Some(canon)
            }
            None => None,
        };

        let normalized_origins: Vec<String> = options
            .allowed_origins
            .into_iter()
            .map(|o| o.trim().trim_end_matches('/').to_ascii_lowercase())
            .filter(|o| !o.is_empty() && o != "*")
            .collect();

        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| format!("failed to bind HTTP listener on {bind_addr}: {e}"))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local socket addr: {e}"))?;

        let (tx, rx) = mpsc::channel::<String>();

        let (existing_jobs, existing_order, max_num) = reload_existing_jobs(&storage_dir);
        let state = Arc::new(SharedState {
            storage_dir,
            inspect_root: canon_inspect_root,
            allowed_origins: normalized_origins,
            bound_port: bound_addr.port(),
            jobs: Mutex::new(existing_jobs),
            job_order: Mutex::new(existing_order),
            job_tx: Mutex::new(Some(tx)),
            dag_caches: Mutex::new(ServiceDagCacheStore::default()),
            next_id: AtomicU64::new(max_num + 1),
            shutdown: AtomicBool::new(false),
        });

        let worker_state = Arc::clone(&state);
        let worker_thread = thread::Builder::new()
            .name("nmr-service-worker".to_string())
            .spawn(move || worker_loop(worker_state, rx))
            .map_err(|e| format!("failed to spawn worker thread: {e}"))?;

        let accept_state = Arc::clone(&state);
        let accept_thread = thread::Builder::new()
            .name("nmr-service-http".to_string())
            .spawn(move || accept_loop(listener, accept_state))
            .map_err(|e| format!("failed to spawn accept thread: {e}"))?;

        Ok(ServiceHandle {
            addr: bound_addr,
            state,
            accept_thread: Some(accept_thread),
            worker_thread: Some(worker_thread),
        })
    }
}

/// Start the hosted NMR pipeline HTTP server in the foreground.
pub fn start_server(bind_addr: &str, storage_dir: PathBuf) -> Result<(), String> {
    ServiceServer::start_server(bind_addr, storage_dir)
}

/// Start the hosted NMR pipeline HTTP server in the foreground with explicit `ServiceOptions`.
pub fn start_server_with_options(
    bind_addr: &str,
    storage_dir: PathBuf,
    options: ServiceOptions,
) -> Result<(), String> {
    ServiceServer::start_server_with_options(bind_addr, storage_dir, options)
}

/// Spawn the hosted NMR pipeline HTTP server in the background and return its bound address + shutdown handle.
pub fn spawn_background_server(
    bind_addr: &str,
    storage_dir: PathBuf,
) -> Result<ServiceHandle, String> {
    ServiceServer::spawn_background(bind_addr, storage_dir)
}

/// Spawn the hosted NMR pipeline HTTP server in the background with explicit `ServiceOptions`.
pub fn spawn_background_server_with_options(
    bind_addr: &str,
    storage_dir: PathBuf,
    options: ServiceOptions,
) -> Result<ServiceHandle, String> {
    ServiceServer::spawn_background_with_options(bind_addr, storage_dir, options)
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn reload_existing_jobs(storage_dir: &Path) -> (BTreeMap<String, JobRecord>, Vec<String>, u64) {
    let mut map = BTreeMap::new();
    let mut order = Vec::new();
    let mut max_num = 0u64;

    if let Ok(entries) = fs::read_dir(storage_dir) {
        let mut recs: Vec<JobRecord> = Vec::new();
        for entry in entries.flatten() {
            let status_path = entry.path().join("status.json");
            if let Ok(txt) = fs::read_to_string(&status_path) {
                if let Ok(rec) = serde_json::from_str::<JobRecord>(&txt) {
                    if let Some(num_part) = rec
                        .job_id
                        .strip_prefix("job-")
                        .and_then(|s| s.split('-').next())
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        max_num = max_num.max(num_part);
                    }
                    recs.push(rec);
                }
            }
        }
        recs.sort_by_key(|r| r.created_at_ms);
        for r in recs {
            order.push(r.job_id.clone());
            map.insert(r.job_id.clone(), r);
        }
    }
    (map, order, max_num)
}

// ============================================================================
// HTTP/1.1 Accept Loop & Request Router
// ============================================================================

fn accept_loop(listener: TcpListener, state: Arc<SharedState>) {
    for incoming in listener.incoming() {
        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = incoming else {
            continue;
        };
        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let req_state = Arc::clone(&state);
        // Handle each HTTP request on a short-lived thread so slow uploads never block polling
        thread::spawn(move || {
            let _ = handle_connection(stream, &req_state);
        });
    }
}

struct HttpRequest {
    method: String,
    path: String,
    host: String,
    duplicate_host: bool,
    origin: Option<String>,
    content_type: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read request line failed: {e}"))?;
    if n == 0 || req_line.trim().is_empty() {
        return Ok(None);
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut content_type = String::new();
    let mut host = String::new();
    let mut seen_host = false;
    let mut duplicate_host = false;
    let mut origin: Option<String> = None;
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header failed: {e}"))?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length header".to_string())?;
                if content_length > MAX_HTTP_BODY_BYTES {
                    return Err("payload exceeds maximum size limit (64 MiB)".to_string());
                }
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_ascii_lowercase();
            } else if key.eq_ignore_ascii_case("host") {
                if seen_host {
                    duplicate_host = true;
                }
                seen_host = true;
                host = v.trim().to_ascii_lowercase();
            } else if key.eq_ignore_ascii_case("origin") {
                let norm = v.trim().trim_end_matches('/').to_ascii_lowercase();
                if !norm.is_empty() {
                    origin = Some(norm);
                }
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("incomplete request body: {e}"))?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        host,
        duplicate_host,
        origin,
        content_type,
        body,
    }))
}

fn media_type_base(content_type: &str) -> &str {
    content_type.split(';').next().unwrap_or("").trim()
}

fn is_json_content_type(content_type: &str) -> bool {
    media_type_base(content_type) == "application/json"
}

fn is_archive_content_type(content_type: &str) -> bool {
    matches!(
        media_type_base(content_type),
        "application/gzip"
            | "application/x-gzip"
            | "application/x-tar"
            | "application/tar"
            | "application/octet-stream"
    )
}

/// Validate the HTTP `Host` header on every request to prevent DNS rebinding against loopback:
/// rejects missing or duplicate `Host`, and requires the host part to be `localhost`, `127.0.0.1`,
/// or `[::1]` with `:port` matching `state.bound_port` (omitting `:port` only when bound to default
/// HTTP/HTTPS ports `80`/`443`) unless `http(s)://{Host}` explicitly matches `state.allowed_origins`.
fn is_valid_request_host(req: &HttpRequest, state: &SharedState) -> bool {
    let req_host = req.host.trim().to_ascii_lowercase();
    if req.duplicate_host || req_host.is_empty() {
        return false;
    }
    let host_http = format!("http://{req_host}");
    let host_https = format!("https://{req_host}");
    if state
        .allowed_origins
        .iter()
        .any(|allowed| allowed == &host_http || allowed == &host_https)
    {
        return true;
    }

    let parse_strict_port = |p: &str| -> Option<u16> {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        p.parse::<u16>().ok()
    };

    let (is_loopback_host, opt_port) = if let Some(after_open) = req_host.strip_prefix('[') {
        let Some((ipv6_body, rest)) = after_open.split_once(']') else {
            return false;
        };
        let port = if rest.is_empty() {
            None
        } else if let Some(p_str) = rest.strip_prefix(':') {
            let Some(p) = parse_strict_port(p_str) else {
                return false;
            };
            Some(p)
        } else {
            return false;
        };
        (ipv6_body == "::1", port)
    } else if let Some((h, p_str)) = req_host.split_once(':') {
        if p_str.contains(':') {
            return false;
        }
        let Some(p) = parse_strict_port(p_str) else {
            return false;
        };
        (matches!(h, "localhost" | "127.0.0.1"), Some(p))
    } else {
        (matches!(req_host.as_str(), "localhost" | "127.0.0.1"), None)
    };

    if !is_loopback_host {
        return false;
    }
    if state.bound_port != 0 {
        match opt_port {
            Some(p) if p == state.bound_port => {}
            None if matches!(state.bound_port, 80 | 443) => {}
            _ => return false,
        }
    }
    true
}

/// Validate `Origin` (when present): requires `is_valid_request_host` to have passed first, then
/// allows strict same-origin (`http(s)://<Host>`) or an explicit entry in `state.allowed_origins`.
/// Returns `Ok(Some(origin))` only when an explicit cross-origin allow-list entry matched (so
/// `Access-Control-Allow-Origin` can echo that specific origin); returns `Ok(None)` for same-origin
/// or non-browser CLI requests (`Access-Control-Allow-Origin` omitted completely); returns `Err`
/// for untrusted cross-origin requests.
fn authorize_request_origin<'a>(
    req: &'a HttpRequest,
    state: &SharedState,
) -> Result<Option<&'a str>, ()> {
    if !is_valid_request_host(req, state) {
        return Err(());
    }
    let Some(ref orig) = req.origin else {
        return Ok(None);
    };
    let same_http = format!("http://{}", req.host);
    let same_https = format!("https://{}", req.host);
    if orig == &same_http || orig == &same_https {
        return Ok(None);
    }
    if state.allowed_origins.iter().any(|allowed| allowed == orig) {
        return Ok(Some(orig.as_str()));
    }
    Err(())
}

fn write_http_response(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Result<(), String> {
    let mut hdr = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n",
        body.len()
    );
    for &(k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");

    stream
        .write_all(hdr.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("failed to write HTTP response: {e}"))
}

fn write_json_with_headers<T: Serialize>(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    extra_headers: &[(&str, &str)],
    payload: &T,
) -> Result<(), String> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{\"error\":\"json\"}".to_vec());
    write_http_response(
        stream,
        status_code,
        status_text,
        "application/json; charset=utf-8",
        extra_headers,
        &bytes,
    )
}

fn write_json<T: Serialize>(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    payload: &T,
) -> Result<(), String> {
    write_json_with_headers(stream, status_code, status_text, &[], payload)
}

fn write_json_error(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    msg: &str,
) -> Result<(), String> {
    #[derive(Serialize)]
    struct ErrBody<'a> {
        error: &'a str,
    }
    write_json(stream, status_code, status_text, &ErrBody { error: msg })
}

fn is_safe_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn handle_connection(mut stream: TcpStream, state: &Arc<SharedState>) -> Result<(), String> {
    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => {
            return write_json_error(&mut stream, 400, "Bad Request", &e);
        }
    };

    if !is_valid_request_host(&req, state) {
        return write_json_error(
            &mut stream,
            403,
            "Forbidden",
            "untrusted or missing HTTP Host header blocked by loopback DNS-rebinding policy",
        );
    }

    let matched_cors_origin = match authorize_request_origin(&req, state) {
        Ok(c) => c,
        Err(()) => {
            return write_json_error(
                &mut stream,
                403,
                "Forbidden",
                "cross-origin request blocked by same-origin policy",
            );
        }
    };

    if req.method == "OPTIONS" {
        let mut cors_hdrs = Vec::new();
        if let Some(orig) = matched_cors_origin {
            cors_hdrs.push(("Access-Control-Allow-Origin", orig));
            cors_hdrs.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            cors_hdrs.push(("Access-Control-Allow-Headers", "Content-Type"));
            cors_hdrs.push(("Vary", "Origin"));
        }
        return write_http_response(
            &mut stream,
            204,
            "No Content",
            "text/plain",
            &cors_hdrs,
            b"",
        );
    }

    let mut cors_extra = Vec::new();
    if let Some(orig) = matched_cors_origin {
        cors_extra.push(("Access-Control-Allow-Origin", orig));
        cors_extra.push(("Vary", "Origin"));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let html = DASHBOARD_HTML.replace("__NMR_VERSION__", crate::VERSION);
            write_http_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                &cors_extra,
                html.as_bytes(),
            )
        }
        ("GET", "/api/v1/health") => {
            #[derive(Serialize)]
            struct HealthResp<'a> {
                status: &'a str,
                version: &'a str,
            }
            write_json_with_headers(
                &mut stream,
                200,
                "OK",
                &cors_extra,
                &HealthResp {
                    status: "ok",
                    version: crate::VERSION,
                },
            )
        }
        ("GET", "/api/v1/demo/ubiquitin") => handle_demo_ubiquitin(&mut stream, &cors_extra),
        ("POST", "/api/v1/inspect") => handle_inspect(
            &mut stream,
            &req.content_type,
            &req.body,
            state,
            &cors_extra,
        ),
        ("POST", "/api/v1/dag/validate") => {
            if !is_json_content_type(&req.content_type) {
                return write_json_error(
                    &mut stream,
                    415,
                    "Unsupported Media Type",
                    "POST /api/v1/dag/validate requires Content-Type: application/json",
                );
            }
            handle_dag_validate(&mut stream, &req.body, &cors_extra)
        }
        ("POST", "/api/v1/dag/compile") => {
            if !is_json_content_type(&req.content_type) {
                return write_json_error(
                    &mut stream,
                    415,
                    "Unsupported Media Type",
                    "POST /api/v1/dag/compile requires Content-Type: application/json",
                );
            }
            handle_dag_compile(&mut stream, &req.body, &cors_extra)
        }
        ("POST", "/api/v1/dag/run") => {
            if !is_json_content_type(&req.content_type) {
                return write_json_error(
                    &mut stream,
                    415,
                    "Unsupported Media Type",
                    "POST /api/v1/dag/run requires Content-Type: application/json",
                );
            }
            handle_dag_run(&mut stream, &req.body, state, &cors_extra)
        }
        ("POST", "/api/v1/jobs") => {
            if !is_json_content_type(&req.content_type) {
                return write_json_error(
                    &mut stream,
                    415,
                    "Unsupported Media Type",
                    "POST /api/v1/jobs requires Content-Type: application/json",
                );
            }
            handle_submit_job(&mut stream, &req.body, state, &cors_extra)
        }
        ("GET", "/api/v1/jobs") => handle_list_jobs(&mut stream, state, &cors_extra),
        ("GET", path) if path.starts_with("/api/v1/jobs/") => {
            let tail = &path["/api/v1/jobs/".len()..];
            if let Some((job_id, artifact)) = tail.split_once('/') {
                handle_get_artifact(&mut stream, job_id, artifact, state, &cors_extra)
            } else {
                handle_get_job(&mut stream, tail, state, &cors_extra)
            }
        }
        _ => write_json_error(&mut stream, 404, "Not Found", "endpoint not found"),
    }
}

fn handle_demo_ubiquitin(
    stream: &mut TcpStream,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    #[derive(Serialize)]
    struct DemoPayload {
        project_name: String,
        sequence: String,
        star_text: String,
        peaks_tsv: String,
    }
    let ref_data = read_star_str(EMBEDDED_UBIQUITIN_STAR, None)?;
    let (peaks, _) = simulate(
        &ref_data,
        &SimConfig {
            seed: 0,
            ..SimConfig::default()
        },
    );
    let peaks_tsv = format_peaks_tsv(&peaks);
    let payload = DemoPayload {
        project_name: "ubiquitin_demo".to_string(),
        sequence: ref_data.one_letter(),
        star_text: EMBEDDED_UBIQUITIN_STAR.to_string(),
        peaks_tsv,
    };
    write_json_with_headers(stream, 200, "OK", cors_extra, &payload)
}

fn handle_inspect(
    stream: &mut TcpStream,
    content_type: &str,
    body: &[u8],
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    if body.is_empty() {
        return write_json_error(
            stream,
            400,
            "Bad Request",
            "POST /api/v1/inspect requires a JSON InspectRequest or tar/tar.gz archive body",
        );
    }

    if is_archive_content_type(content_type) {
        match extract_archive_virtual_entries_bounded(
            "archive_upload",
            body,
            128 * 1024 * 1024,
            32 * 1024 * 1024,
        ) {
            Ok(entries) => {
                let mut inv: WorkspaceInventory = classify_nmr_entries(&entries);
                inv.root_name = "archive_upload".to_string();
                return write_json_with_headers(stream, 200, "OK", cors_extra, &inv);
            }
            Err(e) => {
                return write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    &format!("invalid archive payload: {e}"),
                );
            }
        }
    }

    if !is_json_content_type(content_type) {
        return write_json_error(
            stream,
            415,
            "Unsupported Media Type",
            "POST /api/v1/inspect requires Content-Type: application/json or application/gzip / application/x-tar",
        );
    }

    let inspect_req: InspectRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_json_error(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON inspect request: {e}"),
            );
        }
    };

    if let Some(raw_path) = inspect_req
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let Some(ref canon_root) = state.inspect_root else {
            return write_json_error(
                stream,
                403,
                "Forbidden",
                "server-side path inspection is disabled by default; configure --inspect-root or upload entries/archive",
            );
        };
        let canon_target = match fs::canonicalize(raw_path) {
            Ok(p) => p,
            Err(_) => {
                return write_json_error(
                    stream,
                    403,
                    "Forbidden",
                    "requested path does not exist or is outside allowed inspect_root",
                );
            }
        };
        if !canon_target.starts_with(canon_root) {
            return write_json_error(
                stream,
                403,
                "Forbidden",
                "requested path is outside allowed inspect_root",
            );
        }
        match classify_nmr_workspace(&canon_target) {
            Ok(inv) => write_json_with_headers(stream, 200, "OK", cors_extra, &inv),
            Err(e) => write_json_error(stream, 400, "Bad Request", &e),
        }
    } else if let Some(entries) = inspect_req.entries {
        let mut inv = classify_nmr_entries(&entries);
        if let Some(name) = inspect_req.root_name.filter(|s| !s.trim().is_empty()) {
            inv.root_name = name;
        }
        write_json_with_headers(stream, 200, "OK", cors_extra, &inv)
    } else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "InspectRequest must specify 'entries' (or 'path' when --inspect-root is enabled)",
        )
    }
}

fn parse_dag_request_body(body: &[u8]) -> Result<WorkflowDag, (u16, &'static str, String)> {
    if body.is_empty() {
        return Err((
            400,
            "Bad Request",
            "request body must contain a WorkflowDag JSON object".to_string(),
        ));
    }
    if body.len() > MAX_DAG_JSON_BYTES {
        return Err((
            413,
            "Payload Too Large",
            format!(
                "DAG JSON body ({} bytes) exceeds maximum {} bytes",
                body.len(),
                MAX_DAG_JSON_BYTES
            ),
        ));
    }
    let text = std::str::from_utf8(body).map_err(|e| {
        (
            400,
            "Bad Request",
            format!("DAG JSON body is not valid UTF-8: {e}"),
        )
    })?;
    #[derive(Deserialize)]
    struct WrappedDag {
        dag: WorkflowDag,
    }
    if let Ok(wrapped) = serde_json::from_str::<WrappedDag>(text) {
        return Ok(wrapped.dag);
    }
    dag_from_json(text).map_err(|e| (400, "Bad Request", e.to_string()))
}

fn handle_dag_validate(
    stream: &mut TcpStream,
    body: &[u8],
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    let dag = match parse_dag_request_body(body) {
        Ok(d) => d,
        Err((code, status, msg)) => return write_json_error(stream, code, status, &msg),
    };
    #[derive(Serialize)]
    struct ValidateResp {
        valid: bool,
        workflow_name: String,
        node_count: usize,
        edge_count: usize,
        topological_order: Vec<String>,
    }
    match validate_dag(&dag) {
        Ok(v) => write_json_with_headers(
            stream,
            200,
            "OK",
            cors_extra,
            &ValidateResp {
                valid: true,
                workflow_name: dag.name,
                node_count: dag.nodes.len(),
                edge_count: dag.edges.len(),
                topological_order: v.topological_order,
            },
        ),
        Err(e) => write_json_error(stream, 400, "Bad Request", &e.to_string()),
    }
}

fn handle_dag_compile(
    stream: &mut TcpStream,
    body: &[u8],
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    let dag = match parse_dag_request_body(body) {
        Ok(d) => d,
        Err((code, status, msg)) => return write_json_error(stream, code, status, &msg),
    };
    match compile_dag_manifest(&dag) {
        Ok(manifest) => {
            if let Err(e) = manifest_to_json(&manifest) {
                return write_json_error(stream, 413, "Payload Too Large", &e.to_string());
            }
            write_json_with_headers(stream, 200, "OK", cors_extra, &manifest)
        }
        Err(e) => write_json_error(stream, 400, "Bad Request", &e.to_string()),
    }
}

fn compute_dag_run_input_fingerprint(req: &DagRunRequest) -> String {
    let mut material = String::new();
    material.push_str(if req.dry_run { "dry=1;" } else { "dry=0;" });
    material.push_str(if req.use_demo_fixture {
        "demo=1;"
    } else {
        "demo=0;"
    });
    material.push_str(if req.allow_simulation_demo {
        "allow_sim=1;"
    } else {
        "allow_sim=0;"
    });
    material.push_str(&format!("seed={};", req.seed.unwrap_or(0)));
    material.push_str(&format!("runs={:?};", req.max_runs));
    material.push_str(&format!("steps={:?};", req.max_steps_per_system));
    for (tag, opt) in [
        ("star", req.star_text.as_deref()),
        ("peaks", req.peaks_tsv.as_deref()),
        ("nef", req.nef_text.as_deref()),
        ("seq", req.sequence.as_deref()),
    ] {
        if let Some(txt) = opt {
            material.push_str(tag);
            material.push('=');
            material.push_str(&sha256_hex(txt.as_bytes()));
            material.push(';');
        }
    }
    sha256_hex(material.as_bytes())
}

fn handle_dag_run(
    stream: &mut TcpStream,
    body: &[u8],
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    if body.is_empty() {
        return write_json_error(
            stream,
            400,
            "Bad Request",
            "POST /api/v1/dag/run requires a JSON DagRunRequest body",
        );
    }
    if body.len() > MAX_DAG_RUN_HTTP_BODY_BYTES {
        return write_json_error(
            stream,
            413,
            "Payload Too Large",
            &format!(
                "DAG run request body ({} bytes) exceeds maximum {} bytes",
                body.len(),
                MAX_DAG_RUN_HTTP_BODY_BYTES
            ),
        );
    }

    let run_req: DagRunRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_json_error(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON DagRunRequest: {e}"),
            );
        }
    };

    let manifest = if let Some(m) = run_req.manifest.clone() {
        if let Err(e) = verify_dag_manifest(&m) {
            return write_json_error(stream, 400, "Bad Request", &e.to_string());
        }
        m
    } else if let Some(ref d) = run_req.dag {
        match compile_dag_manifest(d) {
            Ok(m) => m,
            Err(e) => return write_json_error(stream, 400, "Bad Request", &e.to_string()),
        }
    } else {
        return write_json_error(
            stream,
            400,
            "Bad Request",
            "DagRunRequest must specify either 'manifest' or 'dag'",
        );
    };

    let fingerprint = compute_dag_run_input_fingerprint(&run_req);
    let mut cache = state
        .dag_caches
        .lock()
        .ok()
        .and_then(|mut store| store.get_cloned(&fingerprint))
        .unwrap_or_default();

    let resp_payload = if run_req.dry_run {
        match execute_dag_manifest_dry_run(&manifest, &mut cache) {
            Ok(trace) => serde_json::json!({
                "trace": trace,
                "artifacts": {},
                "written_files": [],
            }),
            Err(e) => return write_json_error(stream, 400, "Bad Request", &e.to_string()),
        }
    } else {
        let opts = DagRunOptions {
            star_text: run_req.star_text.clone(),
            peaks_tsv: run_req.peaks_tsv.clone(),
            nef_text: run_req.nef_text.clone(),
            sequence: run_req.sequence.clone(),
            // Strictly in-memory over HTTP: never allow arbitrary host filesystem reads/writes.
            data_root: None,
            output_dir: None,
            use_demo_fixture: run_req.use_demo_fixture,
            allow_simulation_demo: run_req.allow_simulation_demo,
            seed: run_req.seed.unwrap_or(0),
            max_runs: run_req.max_runs.map(|v| v.clamp(1, 64)),
            max_steps_per_system: run_req.max_steps_per_system.map(|v| v.clamp(100, 4000)),
        };
        match execute_dag_manifest_real(&manifest, &mut cache, &opts) {
            Ok(out) => serde_json::json!({
                "trace": out.trace,
                "artifacts": out.artifacts,
                "written_files": out.written_files,
                "nef_text": out.nef_text,
                "report_html": out.report_html,
                "metrics": out.metrics_json,
            }),
            Err(e) => return write_json_error(stream, 400, "Bad Request", &e.to_string()),
        }
    };

    // Persist byte- and entry-bounded content-addressed cache bucket oldest-first (`P2-5`, `S2`, `M1`).
    if let Ok(mut store) = state.dag_caches.lock() {
        store.insert_bounded(
            fingerprint,
            cache,
            MAX_SERVICE_DAG_CACHE_BUCKETS,
            MAX_SERVICE_DAG_CACHE_ENTRIES,
            MAX_SERVICE_DAG_CACHE_BUCKET_BYTES,
            MAX_SERVICE_DAG_CACHE_BYTES,
        );
    }

    write_json_with_headers(stream, 200, "OK", cors_extra, &resp_payload)
}

fn handle_submit_job(
    stream: &mut TcpStream,
    body: &[u8],
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    let submit_req: JobSubmitRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let err_msg = format!("invalid JSON job request: {e}");
            let _ = write_json_error(stream, 400, "Bad Request", &err_msg);
            return Err(err_msg);
        }
    };

    if let Err(validation_err) = validate_job_request(&submit_req) {
        return write_json_error(stream, 400, "Bad Request", &validation_err);
    }

    let seq_num = state.next_id.fetch_add(1, Ordering::SeqCst);
    let ts_ms = now_unix_ms();
    let job_id = format!("job-{seq_num:04}-{:06x}", ts_ms & 0xFF_FFFF);
    let project_name = submit_req
        .project_name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("nmr_job_{seq_num:04}"));

    let job_dir = state.storage_dir.join(&job_id);
    if let Err(e) = fs::create_dir_all(&job_dir) {
        return write_json_error(
            stream,
            500,
            "Internal Server Error",
            &format!("failed to create job directory: {e}"),
        );
    }

    let req_json = serde_json::to_vec_pretty(&submit_req).unwrap_or_default();
    if let Err(e) = fs::write(job_dir.join("request.json"), req_json) {
        return write_json_error(
            stream,
            500,
            "Internal Server Error",
            &format!("failed to persist job request: {e}"),
        );
    }

    let record = JobRecord {
        job_id: job_id.clone(),
        project_name,
        status: "queued".to_string(),
        error: None,
        created_at_ms: ts_ms,
        completed_at_ms: None,
        metrics: None,
        artifacts: None,
    };
    persist_job_status(&job_dir, &record);

    {
        if let Ok(mut jobs) = state.jobs.lock() {
            jobs.insert(job_id.clone(), record);
        }
        if let Ok(mut order) = state.job_order.lock() {
            order.push(job_id.clone());
        }
    }

    let sent = state
        .job_tx
        .lock()
        .ok()
        .and_then(|opt| opt.as_ref().map(|tx| tx.send(job_id.clone()).is_ok()))
        .unwrap_or(false);
    if !sent {
        return write_json_error(
            stream,
            503,
            "Service Unavailable",
            "background worker is shutting down",
        );
    }

    #[derive(Serialize)]
    struct AcceptedResp<'a> {
        job_id: &'a str,
        status: &'a str,
    }
    write_json_with_headers(
        stream,
        202,
        "Accepted",
        cors_extra,
        &AcceptedResp {
            job_id: &job_id,
            status: "queued",
        },
    )
}

fn handle_list_jobs(
    stream: &mut TcpStream,
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    #[derive(Serialize)]
    struct JobsListResp {
        jobs: Vec<JobRecord>,
    }
    let mut list = Vec::new();
    if let (Ok(order), Ok(jobs)) = (state.job_order.lock(), state.jobs.lock()) {
        for id in order.iter().rev() {
            if let Some(rec) = jobs.get(id) {
                list.push(rec.clone());
            }
        }
    }
    write_json_with_headers(stream, 200, "OK", cors_extra, &JobsListResp { jobs: list })
}

fn handle_get_job(
    stream: &mut TcpStream,
    job_id: &str,
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    if !is_safe_job_id(job_id) {
        return write_json_error(stream, 400, "Bad Request", "invalid job id");
    }
    let rec_opt = state
        .jobs
        .lock()
        .ok()
        .and_then(|jobs| jobs.get(job_id).cloned());
    match rec_opt {
        Some(rec) => write_json_with_headers(stream, 200, "OK", cors_extra, &rec),
        None => write_json_error(stream, 404, "Not Found", "job not found"),
    }
}

fn handle_get_artifact(
    stream: &mut TcpStream,
    job_id: &str,
    artifact: &str,
    state: &Arc<SharedState>,
    cors_extra: &[(&str, &str)],
) -> Result<(), String> {
    if !is_safe_job_id(job_id) {
        return write_json_error(stream, 400, "Bad Request", "invalid job id");
    }
    let (filename, content_type, disposition) = match artifact {
        "shifts.str" => (
            "shifts.str",
            "text/plain; charset=utf-8",
            Some(("Content-Disposition", "inline; filename=\"shifts.str\"")),
        ),
        "result.nef" => (
            "result.nef",
            "text/plain; charset=utf-8",
            Some(("Content-Disposition", "inline; filename=\"result.nef\"")),
        ),
        "report.html" => ("report.html", "text/html; charset=utf-8", None),
        _ => return write_json_error(stream, 404, "Not Found", "unknown artifact"),
    };

    let path = state.storage_dir.join(job_id).join(filename);
    let Ok(bytes) = fs::read(&path) else {
        return write_json_error(stream, 404, "Not Found", "artifact not available yet");
    };

    let mut extra: Vec<(&str, &str)> = disposition.into_iter().collect();
    extra.extend_from_slice(cors_extra);
    write_http_response(stream, 200, "OK", content_type, &extra, &bytes)
}

fn validate_job_request(req: &JobSubmitRequest) -> Result<(), String> {
    let has_seq = req.sequence.as_ref().is_some_and(|s| !s.trim().is_empty())
        || req.star_text.as_ref().is_some_and(|s| !s.trim().is_empty())
        || req.nef_text.as_ref().is_some_and(|s| !s.trim().is_empty());
    if !has_seq {
        return Err(
            "job requires `sequence` (FASTA/1-letter), `star_text`, or `nef_text`".to_string(),
        );
    }

    let has_peaks = req.peaks_tsv.as_ref().is_some_and(|s| !s.trim().is_empty())
        || req.nef_text.as_ref().is_some_and(|s| !s.trim().is_empty());
    if !has_peaks {
        return Err("job requires `peaks_tsv` or `nef_text` containing peak lists".to_string());
    }
    Ok(())
}

// ============================================================================
// Background Worker Pipeline
// ============================================================================

fn persist_job_status(job_dir: &Path, rec: &JobRecord) {
    if let Ok(bytes) = serde_json::to_vec_pretty(rec) {
        let _ = fs::write(job_dir.join("status.json"), bytes);
    }
}

fn update_job_state<F: FnOnce(&mut JobRecord)>(state: &Arc<SharedState>, job_id: &str, mutate: F) {
    let mut snapshot = None;
    if let Ok(mut jobs) = state.jobs.lock() {
        if let Some(rec) = jobs.get_mut(job_id) {
            mutate(rec);
            snapshot = Some(rec.clone());
        }
    }
    if let Some(rec) = snapshot {
        persist_job_status(&state.storage_dir.join(job_id), &rec);
    }
}

fn worker_loop(state: Arc<SharedState>, rx: mpsc::Receiver<String>) {
    while let Ok(job_id) = rx.recv() {
        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }
        update_job_state(&state, &job_id, |rec| {
            rec.status = "running".to_string();
        });

        let job_dir = state.storage_dir.join(&job_id);
        match execute_job(&job_id, &job_dir, &state) {
            Ok((metrics, artifacts)) => {
                update_job_state(&state, &job_id, |rec| {
                    rec.status = "completed".to_string();
                    rec.completed_at_ms = Some(now_unix_ms());
                    rec.metrics = Some(metrics);
                    rec.artifacts = Some(artifacts);
                });
            }
            Err(err) => {
                update_job_state(&state, &job_id, |rec| {
                    rec.status = "failed".to_string();
                    rec.completed_at_ms = Some(now_unix_ms());
                    rec.error = Some(err);
                });
            }
        }
    }
}

fn execute_job(
    job_id: &str,
    job_dir: &Path,
    state: &Arc<SharedState>,
) -> Result<(JobMetrics, JobArtifacts), String> {
    let t0 = Instant::now();
    let req_bytes = fs::read(job_dir.join("request.json"))
        .map_err(|e| format!("failed to read job request.json: {e}"))?;
    let req: JobSubmitRequest = serde_json::from_slice(&req_bytes)
        .map_err(|e| format!("failed to parse job request.json: {e}"))?;

    let project_name = state
        .jobs
        .lock()
        .ok()
        .and_then(|j| j.get(job_id).map(|r| r.project_name.clone()))
        .unwrap_or_else(|| job_id.to_string());

    let parsed_nef = match req.nef_text.as_deref() {
        Some(txt) if !txt.trim().is_empty() => Some(read_nef_str(txt)?),
        _ => None,
    };

    // 1. Resolve sequence & Seq_IDs
    let (sequence, seq_ids) =
        if let Some(seq_txt) = req.sequence.as_deref().filter(|s| !s.trim().is_empty()) {
            crate::sequence::parse_sequence_text(seq_txt, req.first_seq_id.unwrap_or(1))?
        } else if let Some(star_txt) = req.star_text.as_deref().filter(|s| !s.trim().is_empty()) {
            let r = read_star_str(star_txt, None)?;
            (r.sequence, r.seq_ids)
        } else if let Some(ref nef_doc) = parsed_nef {
            let r = nef_doc.to_reference()?;
            (r.sequence, r.seq_ids)
        } else {
            return Err("no sequence found in job request".to_string());
        };

    if sequence.is_empty() {
        return Err("parsed sequence has zero residues".to_string());
    }

    // 2. Resolve peak lists
    let peaks: Vec<Peak> =
        if let Some(tsv) = req.peaks_tsv.as_deref().filter(|s| !s.trim().is_empty()) {
            read_peaks_str(tsv)?
        } else if let Some(ref nef_doc) = parsed_nef {
            let p = nef_doc.to_peaks();
            if p.is_empty() {
                return Err("NEF input contains no spectrum peak lists".to_string());
            }
            p
        } else {
            return Err("no peak lists found in job request".to_string());
        };

    // 3. Spin-system assembly & multi-replica simulated annealing
    let build_rep = crate::spinsystems::build_spin_systems_with_options(
        &peaks,
        &Tolerances::default(),
        3,
        false,
        crate::spinsystems::SpinSystemBuildOptions::default(),
    )?;
    for w in &build_rep.warnings {
        eprintln!("Warning: [service] {w}");
    }
    let systems = build_rep.systems;
    let priors = Priors::default();
    let anneal_cfg = AnnealConfig {
        runs: req.n_runs.unwrap_or(16).clamp(1, 256),
        steps_per_system: req.steps_per_system.unwrap_or(1500).clamp(100, 20_000),
        seed: req.seed.unwrap_or(0),
        ..AnnealConfig::default()
    };
    let score_cfg = ScoreConfig {
        seq_ids: Some(seq_ids.clone()),
        ..ScoreConfig::default()
    };

    let assign_res = assign(&systems, &sequence, &priors, &score_cfg, &anneal_cfg);
    let (pred_ref, conf) = to_reference(
        &assign_res,
        &systems,
        &sequence,
        &seq_ids,
        0.0,
        Some(&priors),
    );
    let elapsed_secs = t0.elapsed().as_secs_f64();

    // 4. Write shifts.str (including _Entity_poly_seq so sequence bounds are always preserved)
    let star_out = format_star_with_sequence(&pred_ref, &conf, &project_name);
    fs::write(job_dir.join("shifts.str"), star_out)
        .map_err(|e| format!("failed to write shifts.str: {e}"))?;

    // 5. Predict secondary-shift dihedrals & write canonical NEF v1.1 bundle (result.nef)
    let csi_dihedrals = predict_csi_dihedrals(&pred_ref);
    let assigned_peaks = crate::assigned_peaks::assign_peaks_from_result(
        &peaks,
        &systems,
        &assign_res,
        &sequence,
        &seq_ids,
        Some(&pred_ref),
        &Tolerances::default(),
    );
    let mut nef_doc = NefDocument::from_reference_and_assigned_peaks(
        &project_name,
        &pred_ref,
        Some(&conf),
        &assigned_peaks,
        "A",
    );
    let dih_restraints = build_nef_dihedrals_from_csi(&pred_ref, &csi_dihedrals);
    if !dih_restraints.is_empty() {
        nef_doc
            .dihedral_restraint_lists
            .push(NefDihedralRestraintList {
                name: "default".to_string(),
                potential_type: "square-well-parabolic".to_string(),
                restraints: dih_restraints,
            });
    }
    if let Some(in_nef) = parsed_nef {
        if !in_nef.distance_restraint_lists.is_empty() {
            nef_doc.distance_restraint_lists = in_nef.distance_restraint_lists;
        }
    }
    write_nef_file(job_dir.join("result.nef"), &nef_doc)?;

    // 6. Generate self-contained HTML + SVG quality report (report.html)
    let mut report_in = ReportInput::new(&project_name, pred_ref.clone(), conf.clone());
    report_in.n_peaks = Some(peaks.len());
    report_in.n_spin_systems = Some(systems.len());
    report_in.solver_score = Some(assign_res.score);
    report_in.elapsed_secs = Some(elapsed_secs);
    report_in.engine_label = Some(format!("CPU ({} replicas)", anneal_cfg.runs));
    report_in.systems_and_assignment = Some((systems.clone(), assign_res.clone()));
    report_in.dihedrals = csi_dihedrals;
    let report_html = generate_quality_report_html(&report_in);
    fs::write(job_dir.join("report.html"), report_html)
        .map_err(|e| format!("failed to write report.html: {e}"))?;

    // 7. Compute summary metrics
    let n_residues = sequence.len();
    let n_assignable = sequence
        .iter()
        .enumerate()
        .filter(|&(k, r)| k > 0 && r != "PRO")
        .count();
    let mut n_assigned = 0usize;
    let mut n_hc = 0usize;
    let mut conf_sum = 0.0f64;
    for (s, &pos) in assign_res.position.iter().enumerate() {
        if pos >= 0 {
            n_assigned += 1;
            let c = assign_res.confidence[s];
            conf_sum += c;
            if c >= 0.80 {
                n_hc += 1;
            }
        }
    }
    let mean_confidence = if n_assigned > 0 {
        conf_sum / (n_assigned as f64)
    } else {
        0.0
    };

    let metrics = JobMetrics {
        n_residues,
        n_assignable,
        n_peaks: peaks.len(),
        n_spin_systems: systems.len(),
        n_assigned,
        n_high_confidence: n_hc,
        mean_confidence,
        solver_score: assign_res.score,
        elapsed_secs,
    };
    let artifacts = JobArtifacts {
        shifts_star: format!("/api/v1/jobs/{job_id}/shifts.str"),
        result_nef: format!("/api/v1/jobs/{job_id}/result.nef"),
        report_html: format!("/api/v1/jobs/{job_id}/report.html"),
    };

    Ok((metrics, artifacts))
}

fn format_peaks_tsv(peaks: &[Peak]) -> String {
    let mut out = String::from("experiment\tH\tN\tC\tsign\theight\tvolume\tH2\n");
    for p in peaks {
        let c_str = p.c.map(|v| format!("{v:.3}")).unwrap_or_default();
        let h_str = p.height.map(|v| format!("{v:.2}")).unwrap_or_default();
        let v_str = p.volume.map(|v| format!("{v:.2}")).unwrap_or_default();
        let h2_str = p.h2.map(|v| format!("{v:.4}")).unwrap_or_default();
        out.push_str(&format!(
            "{}\t{:.4}\t{:.3}\t{}\t{}\t{}\t{}\t{}\n",
            p.exp, p.h, p.n, c_str, p.sign, h_str, v_str, h2_str
        ));
    }
    out
}

fn format_star_with_sequence(
    ref_data: &Reference,
    confidence: &BTreeMap<usize, f64>,
    project_name: &str,
) -> String {
    let clean_proj: String = project_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut lines = vec![
        format!(
            "data_{}",
            if clean_proj.is_empty() {
                "ferric_output"
            } else {
                &clean_proj
            }
        ),
        String::new(),
        "save_entity_1".to_string(),
        "   _Entity.Sf_category  entity".to_string(),
        "   _Entity.ID           1".to_string(),
        String::new(),
        "   loop_".to_string(),
        "      _Entity_poly_seq.Entity_ID".to_string(),
        "      _Entity_poly_seq.Num".to_string(),
        "      _Entity_poly_seq.Mon_ID".to_string(),
        String::new(),
    ];
    for (idx, res) in ref_data.sequence.iter().enumerate() {
        let sid = ref_data
            .seq_ids
            .get(idx)
            .copied()
            .unwrap_or((idx + 1) as i32);
        lines.push(format!("      1 {:5} {:3}", sid, res));
    }
    lines.extend([
        "   stop_".to_string(),
        "save_".to_string(),
        String::new(),
        "save_assigned_chem_shift_list_1".to_string(),
        "   _Assigned_chem_shift_list.Sf_category  assigned_chemical_shifts".to_string(),
        String::new(),
        "   loop_".to_string(),
    ]);
    for t in [
        "ID",
        "Entity_ID",
        "Seq_ID",
        "Comp_ID",
        "Atom_ID",
        "Atom_type",
        "Val",
        "Ambiguity_code",
        "Details",
    ] {
        lines.push(format!("      _Atom_chem_shift.{t}"));
    }
    lines.push(String::new());

    let mut entries: Vec<(usize, &str, f64)> = ref_data
        .shifts
        .iter()
        .map(|(&(idx, ref atom), &v)| (idx, atom.as_str(), v))
        .collect();
    entries.sort_by(|&(ia, aa, _), &(ib, ab, _)| {
        let oa = ATOMS.iter().position(|&a| a == aa).unwrap_or(99);
        let ob = ATOMS.iter().position(|&a| a == ab).unwrap_or(99);
        (ia, oa, aa).cmp(&(ib, ob, ab))
    });

    for (i, (idx, atom, v)) in entries.into_iter().enumerate() {
        let det = confidence
            .get(&idx)
            .map(|&c| format!("conf={c:.2}"))
            .unwrap_or_else(|| ".".to_string());
        let atom_type = atom
            .chars()
            .find(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_string())
            .unwrap_or_else(|| "X".to_string());
        lines.push(format!(
            "      {:5} 1 {:5} {:3} {:4} {} {:9.3} 1 {}",
            i + 1,
            ref_data.seq_ids[idx],
            ref_data.sequence[idx],
            atom,
            atom_type,
            v,
            det
        ));
    }
    lines.push("   stop_".to_string());
    lines.push("save_".to_string());
    lines.push(String::new());
    lines.join("\n")
}

fn build_nef_dihedrals_from_csi(
    ref_data: &Reference,
    points: &[crate::report::DihedralPoint],
) -> Vec<NefDihedralRestraint> {
    let mut seq_to_idx = BTreeMap::new();
    for (idx, &sid) in ref_data.seq_ids.iter().enumerate() {
        seq_to_idx.insert(sid, idx);
    }
    let mut out = Vec::new();
    let mut rid = 1usize;
    let mut idx_row = 1usize;

    for pt in points {
        if pt.ss_class == SecondaryStructureClass::Coil {
            continue;
        }
        let Some(&k) = seq_to_idx.get(&pt.seq_id) else {
            continue;
        };
        let has_prev =
            crate::sequence::is_adjacent_pair(Some(&ref_data.seq_ids), k.saturating_sub(1))
                && k > 0;
        let has_next = k + 1 < ref_data.sequence.len()
            && crate::sequence::is_adjacent_pair(Some(&ref_data.seq_ids), k);
        if !has_prev && !has_next {
            continue;
        }
        let tol = match pt.ss_class {
            SecondaryStructureClass::Helix => 20.0,
            SecondaryStructureClass::Strand => 28.0,
            SecondaryStructureClass::Coil => 35.0,
        };

        if has_prev {
            let prev_sid = ref_data.seq_ids[k - 1];
            let prev_res = &ref_data.sequence[k - 1];
            out.push(NefDihedralRestraint::phi(
                idx_row,
                rid,
                "A",
                prev_sid,
                prev_res,
                pt.seq_id,
                &pt.residue,
                pt.phi_deg,
                tol,
                1.0,
            ));
            idx_row += 1;
            rid += 1;
        }

        if has_next {
            let next_sid = ref_data.seq_ids[k + 1];
            let next_res = &ref_data.sequence[k + 1];
            out.push(NefDihedralRestraint::psi(
                idx_row,
                rid,
                "A",
                pt.seq_id,
                &pt.residue,
                next_sid,
                next_res,
                pt.psi_deg,
                tol,
                1.0,
            ));
            idx_row += 1;
            rid += 1;
        }
    }
    out
}

// ============================================================================
// Single-Page Browser Dashboard UI (GET /)
// ============================================================================

const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FERRIC — Automated NMR Resonance Assignment Workbench</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #14b8a6;
    --accent-hover: #0d9488;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 28px;
    background: rgba(17, 24, 39, 0.92);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-badge {
    background: linear-gradient(135deg, #14b8a6, #3b82f6);
    color: #0f172a; font-weight: 800; font-size: 13px;
    padding: 4px 9px; border-radius: 6px;
  }
  header h1 { margin: 0; font-size: 17px; font-weight: 600; }
  .demo-btn {
    background: #1e293b; color: #5eead4; border: 1px solid #14b8a6;
    padding: 8px 14px; border-radius: 8px; font-weight: 600; font-size: 13px;
    cursor: pointer; transition: all 0.15s;
  }
  .demo-btn:hover { background: #14b8a6; color: #0f172a; }
  .layout {
    display: grid;
    grid-template-columns: 390px 1fr;
    gap: 20px;
    padding: 20px 28px;
    max-width: 1600px;
    margin: 0 auto;
  }
  @media (max-width: 1024px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 16px;
  }
  .card h2 { margin: 0 0 12px; font-size: 15px; color: #e2e8f0; }
  label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin: 10px 0 4px; }
  input[type="text"], input[type="number"], textarea {
    width: 100%; background: #0f172a; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 12.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  textarea { resize: vertical; min-height: 78px; }
  .dropzone {
    border: 1.5px dashed #475569; border-radius: 8px;
    padding: 10px; text-align: center; font-size: 12px; color: var(--muted);
    margin-bottom: 8px; cursor: pointer;
  }
  .dropzone.dragover { border-color: var(--accent); background: rgba(20,184,166,0.08); color: #5eead4; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .submit-btn {
    width: 100%; margin-top: 14px; padding: 11px;
    background: var(--accent); color: #042f2e; border: none; border-radius: 8px;
    font-weight: 700; font-size: 14px; cursor: pointer;
  }
  .submit-btn:hover { background: var(--accent-hover); color: #ffffff; }
  .job-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 11px; border-radius: 8px; background: #0f172a;
    border: 1px solid #1e293b; margin-bottom: 6px; cursor: pointer; font-size: 12.5px;
  }
  .job-item.active { border-color: var(--accent); }
  .status-pill {
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; text-transform: uppercase;
  }
  .st-queued, .st-running { background: #fef3c7; color: #92400e; }
  .st-completed { background: #d1fae5; color: #065f46; }
  .st-failed { background: #fee2e2; color: #991b1b; }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 12px;
  }
  .dl-group { display: flex; gap: 8px; flex-wrap: wrap; }
  .dl-link {
    display: inline-block; padding: 7px 12px; border-radius: 7px;
    background: var(--panel-alt); color: #e2e8f0; text-decoration: none;
    border: 1px solid var(--border); font-size: 12.5px; font-weight: 600;
  }
  .dl-link:hover { border-color: var(--accent); color: #5eead4; }
  iframe#report-frame {
    width: 100%; height: 780px; border: 1px solid var(--border);
    border-radius: 10px; background: #f1f5f9;
  }
  .empty-state {
    padding: 80px 24px; text-align: center; color: var(--muted);
    border: 1px dashed var(--border); border-radius: 10px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-badge">FERRIC v__NMR_VERSION__</span>
    <h1>Automated Protein NMR Backbone Assignment &amp; NEF Pipeline</h1>
  </div>
  <button class="demo-btn" id="btn-demo" type="button">Load Synthetic Ubiquitin Demo</button>
</header>

<div class="layout">
  <div>
    <div class="card">
      <h2>Submit Assignment Job</h2>
      <div class="dropzone" id="dropzone">
        Drag &amp; drop <code>.fasta</code>, <code>.str</code>, <code>.tsv</code>, or <code>.nef</code> files here (or click to browse)
        <input type="file" id="file-input" multiple style="display:none">
      </div>
      <label for="inp-project">Project Name</label>
      <input type="text" id="inp-project" value="ubiquitin_run" placeholder="project_name">

      <label for="inp-seq">Sequence (FASTA / 1-Letter) or NMR-STAR (.str)</label>
      <textarea id="inp-seq" placeholder=">ubiquitin&#10;MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"></textarea>

      <label for="inp-peaks">Triple-Resonance Peak List (.tsv)</label>
      <textarea id="inp-peaks" placeholder="experiment&#9;H&#9;N&#9;C&#9;sign&#10;HSQC&#9;8.429&#9;121.93&#9;&#9;1"></textarea>

      <label for="inp-nef">Or Unified NEF v1.1 Document (.nef)</label>
      <textarea id="inp-nef" placeholder="data_nef_project ..."></textarea>

      <div class="row2">
        <div>
          <label for="inp-runs">SA Replicas</label>
          <input type="number" id="inp-runs" value="16" min="1" max="128">
        </div>
        <div>
          <label for="inp-seed">Random Seed</label>
          <input type="number" id="inp-seed" value="0" min="0">
        </div>
      </div>

      <button class="submit-btn" id="btn-submit" type="button">Run Resonance Assignment</button>
      <div id="submit-msg" style="margin-top:8px;font-size:12px;color:#5eead4;"></div>
    </div>

    <div class="card">
      <h2>Submitted Jobs</h2>
      <div id="job-list"><div style="font-size:12px;color:#64748b;">No jobs submitted yet.</div></div>
    </div>
  </div>

  <div>
    <div class="card">
      <div class="toolbar">
        <div>
          <strong id="active-title">Quality Report Viewer</strong>
          <span id="active-status" style="margin-left:10px;"></span>
        </div>
        <div class="dl-group" id="dl-links" style="display:none;">
          <a class="dl-link" id="dl-star" href="#" download="shifts.str">Download NMR-STAR (.str)</a>
          <a class="dl-link" id="dl-nef" href="#" download="result.nef">Download NEF v1.1 (.nef)</a>
          <a class="dl-link" id="dl-html" href="#" download="report.html">Download HTML Report</a>
        </div>
      </div>
      <div id="empty-viewer" class="empty-state">
        Click <strong>Load Synthetic Ubiquitin Demo</strong> above, then press <strong>Run Resonance Assignment</strong> to inspect interactive SVG confidence ribbons, CSI secondary shifts, strip ladders, and Ramachandran plots.
      </div>
      <iframe id="report-frame" style="display:none;" title="Assignment Quality Report"></iframe>
    </div>
  </div>
</div>

<script>
let currentJobId = null;
let loadedReportFor = null;

async function loadDemo() {
  const msg = document.getElementById('submit-msg');
  msg.textContent = 'Loading synthetic ubiquitin fixture...';
  const res = await fetch('/api/v1/demo/ubiquitin');
  const data = await res.json();
  document.getElementById('inp-project').value = data.project_name;
  document.getElementById('inp-seq').value = '>ubiquitin_1_76\n' + data.sequence;
  document.getElementById('inp-peaks').value = data.peaks_tsv;
  document.getElementById('inp-nef').value = '';
  msg.textContent = 'Loaded 76-residue ubiquitin sequence + simulated 7-spectrum peak list.';
}

async function submitJob() {
  const msg = document.getElementById('submit-msg');
  const rawSeq = document.getElementById('inp-seq').value.trim();
  const peaksTsv = document.getElementById('inp-peaks').value.trim();
  const nefText = document.getElementById('inp-nef').value.trim();
  const payload = {
    project_name: document.getElementById('inp-project').value.trim() || 'nmr_job',
    n_runs: parseInt(document.getElementById('inp-runs').value || '16', 10),
    seed: parseInt(document.getElementById('inp-seed').value || '0', 10)
  };
  if (rawSeq.includes('save_') || rawSeq.includes('_Atom_chem_shift')) {
    payload.star_text = rawSeq;
  } else if (rawSeq.length > 0) {
    payload.sequence = rawSeq;
  }
  if (peaksTsv.length > 0) payload.peaks_tsv = peaksTsv;
  if (nefText.length > 0) payload.nef_text = nefText;

  msg.textContent = 'Submitting job...';
  const res = await fetch('/api/v1/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (!res.ok) {
    msg.textContent = 'Error: ' + (data.error || res.statusText);
    return;
  }
  currentJobId = data.job_id;
  loadedReportFor = null;
  msg.textContent = 'Queued ' + data.job_id;
  pollJobs();
}

async function pollJobs() {
  const res = await fetch('/api/v1/jobs');
  if (!res.ok) return;
  const data = await res.json();
  const listEl = document.getElementById('job-list');
  if (!data.jobs || data.jobs.length === 0) return;

  if (!currentJobId) currentJobId = data.jobs[0].job_id;
  listEl.innerHTML = '';
  for (const j of data.jobs) {
    const div = document.createElement('div');
    div.className = 'job-item' + (j.job_id === currentJobId ? ' active' : '');
    div.innerHTML = `<span><strong>${j.project_name}</strong> <small style="color:#64748b">(${j.job_id})</small></span>
                     <span class="status-pill st-${j.status}">${j.status}</span>`;
    div.onclick = () => { currentJobId = j.job_id; loadedReportFor = null; pollActiveJob(); pollJobs(); };
    listEl.appendChild(div);
  }
  pollActiveJob();
}

async function pollActiveJob() {
  if (!currentJobId) return;
  const res = await fetch('/api/v1/jobs/' + currentJobId);
  if (!res.ok) return;
  const j = await res.json();
  document.getElementById('active-title').textContent = j.project_name + ' (' + j.job_id + ')';
  document.getElementById('active-status').innerHTML = `<span class="status-pill st-${j.status}">${j.status}</span>`;

  if (j.status === 'completed' && j.artifacts) {
    document.getElementById('dl-links').style.display = 'flex';
    document.getElementById('dl-star').href = j.artifacts.shifts_star;
    document.getElementById('dl-nef').href = j.artifacts.result_nef;
    document.getElementById('dl-html').href = j.artifacts.report_html;
    if (loadedReportFor !== j.job_id) {
      loadedReportFor = j.job_id;
      document.getElementById('empty-viewer').style.display = 'none';
      const frame = document.getElementById('report-frame');
      frame.style.display = 'block';
      frame.src = j.artifacts.report_html;
    }
  } else if (j.status === 'failed') {
    document.getElementById('dl-links').style.display = 'none';
    document.getElementById('report-frame').style.display = 'none';
    const ev = document.getElementById('empty-viewer');
    ev.style.display = 'block';
    ev.textContent = 'Job failed: ' + (j.error || 'unknown error');
  }
}

function handleFiles(files) {
  for (const f of files) {
    const reader = new FileReader();
    reader.onload = (ev) => {
      const txt = ev.target.result;
      const low = f.name.toLowerCase();
      if (low.endsWith('.nef') || txt.includes('data_nef_')) {
        document.getElementById('inp-nef').value = txt;
      } else if (low.endsWith('.tsv') || txt.startsWith('experiment\t')) {
        document.getElementById('inp-peaks').value = txt;
      } else {
        document.getElementById('inp-seq').value = txt;
      }
    };
    reader.readAsText(f);
  }
}

const dz = document.getElementById('dropzone');
const fi = document.getElementById('file-input');
dz.onclick = () => fi.click();
fi.onchange = (e) => handleFiles(e.target.files);
dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('dragover'); };
dz.ondragleave = () => dz.classList.remove('dragover');
dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('dragover'); handleFiles(e.dataTransfer.files); };

document.getElementById('btn-demo').onclick = loadDemo;
document.getElementById('btn-submit').onclick = submitJob;
setInterval(pollJobs, 1000);
pollJobs();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod dag_service_tests {
    use super::*;
    use crate::nmrstar::read_star_str;
    use crate::peaks::Peak;
    use crate::simulate::{simulate, SimConfig};
    use crate::workflow_dag::{
        preset_backbone_assignment_dag, preset_dynamics_relax_cest_dag, preset_metabolomics_1d_dag,
        DagEdge, DagNode, NodeKind, SIMULATION_DEMO_PROVENANCE_TAG,
    };

    fn format_peaks_tsv(peaks: &[Peak]) -> String {
        let mut out = String::from("experiment\tH\tN\tC\tsign\theight\n");
        for p in peaks {
            let c_str =
                p.c.map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| ".".to_string());
            let h_str = p
                .height
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "100.0".to_string());
            out.push_str(&format!(
                "{}\t{:.4}\t{:.4}\t{c_str}\t{}\t{h_str}\n",
                p.exp, p.h, p.n, p.sign
            ));
        }
        out
    }

    fn http_post_json(
        addr: SocketAddr,
        path: &str,
        content_type: &str,
        body: &[u8],
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to test service");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("set read timeout");
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).expect("write head");
        stream.write_all(body).expect("write body");
        stream.flush().expect("flush");

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read response");
        let full = String::from_utf8_lossy(&raw).into_owned();
        let (hdr, resp_body) = full.split_once("\r\n\r\n").expect("valid HTTP response");
        let status = hdr
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .expect("HTTP status code");
        (status, resp_body.to_string())
    }

    #[test]
    fn test_service_dag_validate_compile_run_caching_and_integrity_rejection() {
        let tmp =
            std::env::temp_dir().join(format!("ferric_service_dag_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let mut handle =
            spawn_background_server("127.0.0.1:0", tmp.clone()).expect("spawn test service");
        let addr = handle.local_addr();

        let bb_dag = preset_backbone_assignment_dag();
        let bb_dag_json = serde_json::to_vec(&bb_dag).expect("serialize backbone DAG");

        // 1. Content-Type enforcement (`415`)
        let (status_415, _) =
            http_post_json(addr, "/api/v1/dag/validate", "text/plain", &bb_dag_json);
        assert_eq!(status_415, 415);

        // 2. Oversized body cap enforcement (`413`)
        let oversized = vec![b' '; MAX_DAG_JSON_BYTES + 16];
        let (status_413, _) =
            http_post_json(addr, "/api/v1/dag/validate", "application/json", &oversized);
        assert_eq!(status_413, 413);

        // 3. `/api/v1/dag/validate` valid & invalid DAG
        let (st_val, body_val) = http_post_json(
            addr,
            "/api/v1/dag/validate",
            "application/json",
            &bb_dag_json,
        );
        assert_eq!(st_val, 200, "validate response: {body_val}");
        let val_json: serde_json::Value = serde_json::from_str(&body_val).expect("parse validate");
        assert_eq!(val_json["valid"], serde_json::Value::Bool(true));
        assert_eq!(val_json["node_count"], serde_json::Value::from(5));

        let bad_dag = WorkflowDag {
            name: "TypeMismatch".to_string(),
            description: String::new(),
            nodes: vec![
                DagNode::new("ingest", NodeKind::IngestBrukerVarian, "Ingest"),
                DagNode::new("chem", NodeKind::MetabolomicsChemometrics, "Chem"),
            ],
            edges: vec![DagEdge::new("ingest", "raw_fid", "chem", "spectrum_1d")],
        };
        let (st_bad, _) = http_post_json(
            addr,
            "/api/v1/dag/validate",
            "application/json",
            &serde_json::to_vec(&bad_dag).expect("bad dag"),
        );
        assert_eq!(st_bad, 400);

        // 4. `/api/v1/dag/compile` returns verified ferric-dag-v1 manifest
        let (st_comp, body_comp) = http_post_json(
            addr,
            "/api/v1/dag/compile",
            "application/json",
            &bb_dag_json,
        );
        assert_eq!(st_comp, 200, "compile response: {body_comp}");
        let manifest: DagManifest = serde_json::from_str(&body_comp).expect("parse manifest");
        assert_eq!(manifest.schema, "ferric-dag-v1");

        // 5a. `/api/v1/dag/run` with `star_text` alone and `allow_simulation_demo: false`
        //     MUST fail closed (`400`) — never silently simulate peaks from reference shifts.
        let silent_sim_req = DagRunRequest {
            manifest: Some(manifest.clone()),
            dag: None,
            star_text: Some(EMBEDDED_UBIQUITIN_STAR.to_string()),
            peaks_tsv: None,
            nef_text: None,
            sequence: None,
            dry_run: false,
            use_demo_fixture: false,
            allow_simulation_demo: false,
            seed: Some(0),
            max_runs: Some(4),
            max_steps_per_system: Some(250),
        };
        let (st_silent, body_silent) = http_post_json(
            addr,
            "/api/v1/dag/run",
            "application/json",
            &serde_json::to_vec(&silent_sim_req).expect("serialize silent sim req"),
        );
        assert_eq!(
            st_silent, 400,
            "ProcessFidNus without peaks or allow_simulation_demo must fail closed: {body_silent}"
        );
        assert!(
            body_silent.contains("allow_simulation_demo"),
            "expected allow_simulation_demo explanation, got: {body_silent}"
        );

        // 5b. `/api/v1/dag/run` with supplied measured peaks + sequence (no simulation demo),
        //     called twice identically -> 100% idempotent (Probe d: BOTH return identical
        //     non-null `nef_text`, `report_html`, `artifacts`, and `metrics`).
        let ubq_ref = read_star_str(EMBEDDED_UBIQUITIN_STAR, None).expect("parse ubiquitin");
        let (ubq_peaks, _) = simulate(&ubq_ref, &SimConfig::default());
        let ubq_peaks_tsv = format_peaks_tsv(&ubq_peaks);
        let run_req = DagRunRequest {
            manifest: Some(manifest.clone()),
            dag: None,
            star_text: None,
            peaks_tsv: Some(ubq_peaks_tsv),
            nef_text: None,
            sequence: Some(ubq_ref.one_letter()),
            dry_run: false,
            use_demo_fixture: false,
            allow_simulation_demo: false,
            seed: Some(0),
            max_runs: Some(4),
            max_steps_per_system: Some(250),
        };
        let run_body = serde_json::to_vec(&run_req).expect("serialize run req");
        let (st_run1, body_run1) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &run_body);
        assert_eq!(st_run1, 200, "run 1 response: {body_run1}");
        let r1: serde_json::Value = serde_json::from_str(&body_run1).expect("parse run 1");
        assert_eq!(r1["trace"]["executed_count"], serde_json::Value::from(5));
        assert_eq!(r1["trace"]["cache_hit_count"], serde_json::Value::from(0));
        let nef1 = r1["nef_text"]
            .as_str()
            .expect("call 1 must return non-null nef_text");
        assert!(nef1.contains("data_nef_"));
        assert!(
            !nef1.contains(SIMULATION_DEMO_PROVENANCE_TAG),
            "measured-peaks run must NOT carry SIMULATION_DEMO tag"
        );
        assert!(r1["report_html"].as_str().is_some());
        assert!(r1["metrics"]["n_assigned"].as_u64().unwrap_or(0) > 10);

        let (st_run2, body_run2) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &run_body);
        assert_eq!(st_run2, 200, "run 2 response: {body_run2}");
        let r2: serde_json::Value = serde_json::from_str(&body_run2).expect("parse run 2");
        assert_eq!(r2["trace"]["executed_count"], serde_json::Value::from(0));
        assert_eq!(r2["trace"]["cache_hit_count"], serde_json::Value::from(5));
        assert_eq!(
            r2["nef_text"], r1["nef_text"],
            "repeat POST /api/v1/dag/run must return identical non-null nef_text"
        );
        assert_eq!(
            r2["report_html"], r1["report_html"],
            "repeat POST /api/v1/dag/run must return identical non-null report_html"
        );
        assert_eq!(
            r2["artifacts"], r1["artifacts"],
            "repeat POST /api/v1/dag/run must return identical artifacts"
        );
        assert_eq!(
            r2["metrics"], r1["metrics"],
            "repeat POST /api/v1/dag/run must return identical metrics"
        );

        // 5c. `/api/v1/dag/run` with `allow_simulation_demo: true` stamps NEF, HTML, and trace,
        //     and is also 100% idempotent on repeat calls.
        let demo_req = DagRunRequest {
            manifest: Some(manifest.clone()),
            allow_simulation_demo: true,
            use_demo_fixture: true,
            seed: Some(0),
            max_runs: Some(4),
            max_steps_per_system: Some(250),
            ..DagRunRequest::default()
        };
        let demo_body = serde_json::to_vec(&demo_req).expect("serialize demo req");
        let (st_d1, body_d1) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &demo_body);
        assert_eq!(st_d1, 200, "demo 1 response: {body_d1}");
        let d1: serde_json::Value = serde_json::from_str(&body_d1).expect("parse demo 1");
        assert!(d1["nef_text"]
            .as_str()
            .is_some_and(|s| s.contains(SIMULATION_DEMO_PROVENANCE_TAG)));
        assert!(d1["report_html"]
            .as_str()
            .is_some_and(|s| s.contains(SIMULATION_DEMO_PROVENANCE_TAG)));
        let (st_d2, body_d2) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &demo_body);
        assert_eq!(st_d2, 200, "demo 2 response: {body_d2}");
        let d2: serde_json::Value = serde_json::from_str(&body_d2).expect("parse demo 2");
        assert_eq!(d2["trace"]["executed_count"], serde_json::Value::from(0));
        assert_eq!(d2["trace"]["cache_hit_count"], serde_json::Value::from(5));
        assert_eq!(d2["nef_text"], d1["nef_text"]);
        assert_eq!(d2["artifacts"], d1["artifacts"]);

        // 6. `/api/v1/dag/run` rejects tampered manifest (reversed nodes + forged node_sha256)
        let mut forged = manifest.clone();
        forged.nodes.reverse();
        for n in &mut forged.nodes {
            n.node_sha256 = "forged".to_string();
        }
        let forged_req = DagRunRequest {
            manifest: Some(forged),
            dry_run: true,
            ..DagRunRequest::default()
        };
        let (st_forged, body_forged) = http_post_json(
            addr,
            "/api/v1/dag/run",
            "application/json",
            &serde_json::to_vec(&forged_req).expect("serialize forged req"),
        );
        assert_eq!(st_forged, 400, "forged manifest must return 400");
        assert!(
            body_forged.contains("Manifest integrity mismatch"),
            "expected integrity mismatch error, got: {body_forged}"
        );

        // 6b. `/api/v1/dag/run` fails closed (`400`) on non-wired stages (`dynamics` preset)
        let dyn_req = DagRunRequest {
            dag: Some(preset_dynamics_relax_cest_dag()),
            allow_simulation_demo: true,
            use_demo_fixture: true,
            dry_run: false,
            ..DagRunRequest::default()
        };
        let (st_dyn, body_dyn) = http_post_json(
            addr,
            "/api/v1/dag/run",
            "application/json",
            &serde_json::to_vec(&dyn_req).expect("serialize dyn req"),
        );
        assert_eq!(
            st_dyn, 400,
            "non-executable dynamics stage must fail closed"
        );
        assert!(
            body_dyn.contains("not executable"),
            "expected not executable error, got: {body_dyn}"
        );

        // 7. `/api/v1/dag/run` real metabolomics demo execution + idempotent cache hit
        let metab_req = DagRunRequest {
            dag: Some(preset_metabolomics_1d_dag()),
            use_demo_fixture: true,
            allow_simulation_demo: true,
            seed: Some(7),
            ..DagRunRequest::default()
        };
        let metab_body = serde_json::to_vec(&metab_req).expect("serialize metab req");
        let (st_metab, body_metab) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &metab_body);
        assert_eq!(st_metab, 200, "metab response: {body_metab}");
        let rm: serde_json::Value = serde_json::from_str(&body_metab).expect("parse metab");
        assert_eq!(rm["trace"]["executed_count"], serde_json::Value::from(4));
        assert!(rm["metrics"]["n_samples"].as_u64().unwrap_or(0) >= 8);
        let (st_metab2, body_metab2) =
            http_post_json(addr, "/api/v1/dag/run", "application/json", &metab_body);
        assert_eq!(st_metab2, 200, "metab 2 response: {body_metab2}");
        let rm2: serde_json::Value = serde_json::from_str(&body_metab2).expect("parse metab 2");
        assert_eq!(rm2["trace"]["executed_count"], serde_json::Value::from(0));
        assert_eq!(rm2["trace"]["cache_hit_count"], serde_json::Value::from(4));
        assert_eq!(rm2["artifacts"], rm["artifacts"]);
        assert_eq!(rm2["metrics"], rm["metrics"]);

        handle.shutdown();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_service_dag_cache_byte_bounded_eviction() {
        use crate::workflow_dag::{CachedArtifact, NodeKind};

        let make_bucket = |tag: &str, payload_len: usize| -> DagArtifactCache {
            let mut c = DagArtifactCache::new();
            c.insert(CachedArtifact {
                cache_key: format!("key_{tag}"),
                node_sha256: format!("sha_{tag}"),
                kind: NodeKind::IngestBrukerVarian,
                input_fingerprint: format!("fp_{tag}"),
                dry_run: false,
                output_digest: format!("out_{tag}"),
                summary: format!("sum_{tag}"),
                payload_json: Some("x".repeat(payload_len)),
                warnings: Vec::new(),
            });
            c
        };

        let mut store = ServiceDagCacheStore::default();
        // Insert keys out of alphabetical order ("fp_z" oldest, then "fp_a", then "fp_m").
        store.insert_bounded("fp_z".to_string(), make_bucket("z", 200), 16, 256, 512, 600);
        store.insert_bounded("fp_a".to_string(), make_bucket("a", 200), 16, 256, 512, 600);
        // Adding a 3rd 200-byte bucket exceeds total cap 600 -> evicts TRUE oldest ("fp_z"), NOT "fp_a".
        store.insert_bounded("fp_m".to_string(), make_bucket("m", 200), 16, 256, 512, 600);
        assert!(store.total_bytes <= 600);
        assert!(!store.buckets.contains_key("fp_z"));
        assert!(store.buckets.contains_key("fp_a"));
        assert!(store.buckets.contains_key("fp_m"));

        // Oversized single bucket (> max_bucket_bytes) is rejected without evicting existing ones.
        store.insert_bounded(
            "fp_huge".to_string(),
            make_bucket("huge", 4096),
            16,
            256,
            512,
            600,
        );
        assert!(!store.buckets.contains_key("fp_huge"));
        assert!(store.buckets.contains_key("fp_a"));
        assert!(store.buckets.contains_key("fp_m"));
    }
}
