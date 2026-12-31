use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use ndarray::Array1;
use once_cell::sync::Lazy;
use pgrx::datum::DatumWithOid;
use pgrx::prelude::*;

use infer_vindex::{EmbeddingTable, FeatureMeta, SilentLoadCallbacks, VectorIndex, VindexConfig};

use crate::backend::{grid::GridBackend, mmap::MmapBackend, remote::RemoteBackend, Backend};
use crate::error::PgInferError;
use crate::gucs;

// ---------------------------------------------------------------------------
// Observability counters
// ---------------------------------------------------------------------------

static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static TOTAL_QUERIES: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Per-backend (process-local) model handle
// ---------------------------------------------------------------------------

/// Everything needed to run gate-KNN / feature-meta queries against a
/// locally mmap'd vindex.
///
/// `MmapBackend` wraps an `Arc<ModelHandle>`; remote-only backends don't
/// hold one.  Everything in this struct is demand-paged from disk.
pub struct ModelHandle {
    embeddings: EmbeddingTable,
    pub tokenizer: Arc<infer_vindex::tokenizers::Tokenizer>,
    pub config: VindexConfig,
    backend: ModelBackend,
}

enum ModelBackend {
    Mmap { vindex: VectorIndex },
}

// SAFETY: VectorIndex uses mmap with raw pointers.  It is safe to send
// across threads (the mmap region is process-wide), and the PG backend is
// single-threaded.  `BACKEND_CACHE` requires `Send`.
unsafe impl Send for ModelBackend {}
unsafe impl Sync for ModelBackend {}

impl ModelHandle {
    /// The scaled embedding of one token.  Errors when the tokenizer produced
    /// an id the embedding matrix does not cover.
    pub fn embed_token(&self, token: u32) -> Result<Array1<f32>, PgInferError> {
        self.embeddings.row(token).ok_or_else(|| {
            PgInferError::Config(format!(
                "tokenizer.json produced token {token}, but the model has {} embeddings",
                self.config.vocab_size
            ))
        })
    }

    pub fn gate_knn(
        &self,
        layer: usize,
        query: &ndarray::Array1<f32>,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        match &self.backend {
            ModelBackend::Mmap { vindex } => vindex.gate_knn(layer, query, top_k),
        }
    }

    pub fn num_features(&self, layer: usize) -> usize {
        match &self.backend {
            ModelBackend::Mmap { vindex } => vindex.num_features(layer),
        }
    }

    pub fn feature_meta(&self, layer: usize, feature_idx: usize) -> Option<FeatureMeta> {
        match &self.backend {
            ModelBackend::Mmap { vindex } => vindex.feature_meta(layer, feature_idx),
        }
    }

    pub fn approx_resident_bytes(&self) -> usize {
        match &self.backend {
            ModelBackend::Mmap { vindex } => {
                vindex.approx_resident_bytes() + self.embeddings.mapped_bytes()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Backend cache with LRU eviction
// ---------------------------------------------------------------------------

struct CacheEntry {
    row: BackendRow,
    backend: Arc<dyn Backend>,
    resident_bytes: usize,
}

/// Process-local cache of loaded backends, keyed by model name.
///
/// One entry per model.  MmapBackend entries share underlying mmap pages
/// across PG backends via the kernel page cache; RemoteBackend entries
/// each own a dedicated HTTP runtime thread.
///
/// Enforces the `infer.max_memory` GUC by tracking approximate resident
/// bytes and evicting least-recently-used entries when over budget.
struct BackendCache {
    entries: HashMap<String, CacheEntry>,
    /// LRU order — front is oldest access, back is newest.
    lru: Vec<String>,
    total_bytes: usize,
}

impl BackendCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: Vec::new(),
            total_bytes: 0,
        }
    }

    /// Move `name` to the back (most recently used) of the LRU list.
    fn touch(&mut self, name: &str) {
        if let Some(pos) = self.lru.iter().position(|n| n == name) {
            self.lru.remove(pos);
        }
        self.lru.push(name.to_string());
    }

    /// Insert a new backend and evict LRU entries if over budget.  Returns the
    /// total size when it is still over budget afterwards.
    fn insert(
        &mut self,
        name: String,
        row: BackendRow,
        backend: Arc<dyn Backend>,
    ) -> Option<usize> {
        let resident_bytes = backend.approx_resident_bytes();

        // Remove old entry if re-inserting (reload scenario).
        if let Some(old) = self.entries.remove(&name) {
            self.total_bytes = self.total_bytes.saturating_sub(old.resident_bytes);
            self.lru.retain(|n| n != &name);
        }

        self.entries.insert(
            name.clone(),
            CacheEntry {
                row,
                backend,
                resident_bytes,
            },
        );
        self.total_bytes += resident_bytes;
        self.lru.push(name.clone());

        self.evict_if_needed(&name)
    }

    /// Evict oldest entries until under budget, skipping `keep`.
    fn evict_if_needed(&mut self, keep: &str) -> Option<usize> {
        let max_bytes = gucs::MAX_MEMORY_MB.get() as usize * 1024 * 1024;
        while self.total_bytes > max_bytes {
            let Some(victim) = self.lru.iter().find(|n| *n != keep).cloned() else {
                break;
            };
            self.remove(&victim);
        }
        (self.total_bytes > max_bytes).then_some(self.total_bytes)
    }

    fn remove(&mut self, name: &str) {
        if let Some(entry) = self.entries.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.resident_bytes);
            // Drop the Arc — if this was the last reference, the backend's
            // Drop handler runs (e.g. CancellableClient sends Cmd::Shutdown).
        }
        self.lru.retain(|n| n != name);
    }

    /// The cached backend for `name`, if it was built from this same `row`.
    fn get(&mut self, name: &str, row: &BackendRow) -> Option<Arc<dyn Backend>> {
        let entry = self.entries.get(name).filter(|e| e.row == *row)?;
        let backend = Arc::clone(&entry.backend);
        self.touch(name);
        Some(backend)
    }
}

static BACKEND_CACHE: Lazy<Mutex<BackendCache>> = Lazy::new(|| Mutex::new(BackendCache::new()));

fn lock_cache() -> Result<MutexGuard<'static, BackendCache>, PgInferError> {
    BACKEND_CACHE
        .lock()
        .map_err(|e| PgInferError::Internal(format!("cache lock poisoned: {e}")))
}

/// Resolve the model name for a query function.
///
/// If `explicit` is `Some`, use that.  Otherwise fall back to the
/// `infer.default_model` GUC.
pub fn resolve_model_name(explicit: Option<&str>) -> Result<String, PgInferError> {
    if let Some(name) = explicit {
        return Ok(name.to_string());
    }
    gucs::default_model().ok_or(PgInferError::NoDefaultModel)
}

/// Run a closure against the named model's backend.
///
/// Unless cached, the backend is loaded according to the model's row in
/// `infer.models` (`backend = 'local'` → mmap, `backend = 'remote'` →
/// `RemoteBackend::connect`).  The `Arc` is cloned and the mutex is
/// released before calling `f`, so the closure does not block other
/// model access in the backend.
pub fn with_backend<F, R>(model_name: &str, f: F) -> Result<R, PgInferError>
where
    F: FnOnce(&dyn Backend) -> Result<R, PgInferError>,
{
    let _span = tracing::info_span!("with_backend", model = %model_name).entered();

    TOTAL_QUERIES.fetch_add(1, Ordering::Relaxed);

    // Look the model up on every call, not only on a miss: another session may
    // have replaced or dropped it, and the current role has to be allowed to
    // read the registry.
    let row = fetch_backend_row(model_name)?;
    let cached = lock_cache()?.get(model_name, &row);

    let handle = match cached {
        Some(backend) => {
            CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            backend
        }
        None => {
            CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
            // Neither loading nor logging may happen under the cache lock.  A
            // panic would poison it, and a log call can be cancelled by a
            // longjmp that leaves it locked forever.
            let backend = load_backend(model_name, &row)?;
            let over_budget =
                lock_cache()?.insert(model_name.to_string(), row, Arc::clone(&backend));
            if let Some(bytes) = over_budget {
                tracing::warn!(
                    model = %model_name,
                    mapped_mb = bytes / (1024 * 1024),
                    "model exceeds infer.max_memory; consider raising it"
                );
            }
            backend
        }
    };

    f(&*handle)
}

/// Return cache statistics: (hits, misses, total_queries, loaded_models, total_bytes).
pub fn cache_stats() -> (u64, u64, u64, usize, usize) {
    let hits = CACHE_HITS.load(Ordering::Relaxed);
    let misses = CACHE_MISSES.load(Ordering::Relaxed);
    let total = TOTAL_QUERIES.load(Ordering::Relaxed);
    let (models, bytes) = BACKEND_CACHE
        .lock()
        .map(|c| (c.entries.len(), c.total_bytes))
        .unwrap_or((0, 0));
    (hits, misses, total, models, bytes)
}

/// Evict a model from the process-local cache.
pub fn evict(model_name: &str) {
    if let Ok(mut cache) = BACKEND_CACHE.lock() {
        cache.remove(model_name);
    }
}

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------

/// What a backend is built from.  A cached one is reused while this is equal.
#[derive(PartialEq)]
struct BackendRow {
    vindex_path: String,
    backend: String,
    server_url: Option<String>,
    server_model: Option<String>,
    /// Seconds since the epoch.  Tells a re-registration of the same path from
    /// the original.
    registered_at: f64,
    timeout: Duration,
}

fn fetch_backend_row(model_name: &str) -> Result<BackendRow, PgInferError> {
    let row = Spi::connect(|client| {
        let mut result = client.select(
            "SELECT vindex_path, backend, server_url, server_model, \
                    extract(epoch FROM registered_at)::float8 \
             FROM infer.models WHERE model_name = $1",
            Some(1),
            &[DatumWithOid::from(model_name)],
        )?;

        if let Some(row) = result.next() {
            let vindex_path: String = row.get(1)?.unwrap_or_default();
            let backend: String = row.get(2)?.unwrap_or_else(|| "local".to_string());
            let mut server_url: Option<String> = row.get(3)?;
            if backend == "remote" {
                server_url = server_url.or_else(gucs::default_server_url);
            }
            return Ok::<_, pgrx::spi::SpiError>(Some(BackendRow {
                vindex_path,
                backend,
                server_url,
                server_model: row.get(4)?,
                registered_at: row.get(5)?.unwrap_or_default(),
                timeout: gucs::remote_timeout(),
            }));
        }
        Ok(None)
    })?;

    row.ok_or_else(|| PgInferError::ModelNotFound {
        name: model_name.to_string(),
    })
}

fn load_backend(model_name: &str, row: &BackendRow) -> Result<Arc<dyn Backend>, PgInferError> {
    match row.backend.as_str() {
        "remote" => {
            let url = row.server_url.as_deref().ok_or_else(|| {
                PgInferError::Config(format!(
                    "model '{model_name}' has no server_url, and \
                     infer.default_server_url is not set"
                ))
            })?;
            let backend = RemoteBackend::connect(
                url,
                row.server_model.as_deref(),
                gucs::server_api_key()?.as_deref(),
                row.timeout,
                crate::interrupt::pg_interrupt_tick,
            )?;
            Ok(Arc::new(backend))
        }
        "local" | "" => {
            let handle = Arc::new(load_from_path(Path::new(&row.vindex_path))?);
            Ok(Arc::new(MmapBackend::new(handle)))
        }
        "grid" => {
            let grid_url = gucs::grid_url().ok_or_else(|| {
                PgInferError::Internal(format!(
                    "model '{}' uses backend='grid' but infer.grid_url is not set",
                    model_name
                ))
            })?;
            let model_id = row.server_url.as_deref().unwrap_or(model_name);
            let backend = GridBackend::connect(
                model_id,
                &grid_url,
                gucs::server_api_key()?,
                gucs::grid_poll_interval(),
                row.timeout,
            )?;
            Ok(Arc::new(backend))
        }
        other => Err(PgInferError::Internal(format!(
            "unknown backend '{}' for model '{}' (expected 'local', 'remote', or 'grid')",
            other, model_name
        ))),
    }
}

/// Load a `ModelHandle` directly from a vindex directory path (mmap).
pub fn load_from_path(path: &Path) -> Result<ModelHandle, PgInferError> {
    let mut callbacks = SilentLoadCallbacks;

    // Load the vindex (gate vectors + metadata, mmap'd).
    let vindex = VectorIndex::load_vindex(path, &mut callbacks)?;

    // Both files are optional in the format, because a client that only runs
    // attention needs neither.  Every function here needs both, and without
    // them each query would return no rows instead of an error.
    let tokenizer = vindex
        .tokenizer()
        .filter(|_| vindex.total_gate_vectors() > 0 && vindex.total_down_meta() > 0)
        .ok_or_else(|| {
            PgInferError::Config(format!(
                "{} has no gate vectors or no feature metadata; pg_infer needs \
                 gate_vectors.bin and down_meta.bin",
                path.display()
            ))
        })?;

    let config = infer_vindex::load_vindex_config(path)?;
    let embeddings = EmbeddingTable::open(path, &config)?;

    Ok(ModelHandle {
        embeddings,
        tokenizer,
        config,
        backend: ModelBackend::Mmap { vindex },
    })
}
