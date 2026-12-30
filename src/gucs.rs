use std::ffi::CString;

use pgrx::{GucContext, GucFlags, GucRegistry, GucSetting};

use crate::error::PgInferError;

/// Session-level default model name.  When a query function omits the
/// `model` parameter it falls back to this GUC.
pub static DEFAULT_MODEL: GucSetting<Option<CString>> = GucSetting::<Option<CString>>::new(None);

/// Base directory for cached vindex files, relative to `$PGDATA` unless
/// an absolute path is given.
pub static DATA_DIRECTORY: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c"infer"));

/// Maximum aggregate RSS (megabytes) for all loaded vindexes in this
/// backend.  Used for LRU eviction decisions.
pub static MAX_MEMORY_MB: GucSetting<i32> = GucSetting::<i32>::new(8192);

/// Whether `infer_create_model` may download from HuggingFace when the
/// source is a model ID or `hf://` URI.
pub static AUTO_DOWNLOAD: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Gate score threshold for describe()/implies().
///
/// 0 means adaptive: a tenth of the query's best score.  Gate scores have no
/// common scale (Qwen 0.5B peaks near 0.1, BitNet above 300), so no fixed
/// value suits every model.  A positive value is a fixed threshold.
pub static GATE_THRESHOLD: GucSetting<f64> = GucSetting::<f64>::new(0.0);

/// Top-K features per layer for describe().
pub static DESCRIBE_TOP_K: GucSetting<i32> = GucSetting::<i32>::new(20);

/// Embedding mode for walk(): "average" or "last".
///
/// "last" matches the LARQL CLI behavior: use only the last token's
/// embedding as the query vector.  This produces stronger, more
/// interpretable activations because transformers build up a
/// representation across tokens — the last position captures the full
/// context.  "average" averages all token embeddings (including any
/// special tokens), which dilutes the signal for longer prompts.
pub static WALK_EMBED_MODE: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c"last"));

/// Tracing log level: controls which events are emitted to PostgreSQL logs.
/// Valid values: "error", "warn", "info", "debug", "trace".
pub static LOG_LEVEL: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c"info"));

/// Maximum layers to query in similar_to() for performance.
///
/// When a model has more layers than this value, sample evenly across
/// layers instead of querying all. Set to 0 for no limit (query all
/// layers). Lower values trade some accuracy for speed.
pub static SIMILARITY_MAX_LAYERS: GucSetting<i32> = GucSetting::<i32>::new(0);

/// Whether to use parallel processing for similarity queries.
///
/// When true, similar_to() queries layers in parallel using Rayon.
/// Provides 4-8x speedup on multi-core systems but increases CPU usage.
pub static PARALLEL_SIMILARITY: GucSetting<bool> = GucSetting::<bool>::new(false);

// ---------------------------------------------------------------------------
// Remote backend configuration
// ---------------------------------------------------------------------------

/// Default larql-server URL when a model registered with backend='remote'
/// omits `server_url`.  E.g. `http://localhost:8080` or (once UDS lands)
/// `uds:///run/larql.sock`.
pub static DEFAULT_SERVER_URL: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(None);

/// File holding the bearer token for larql-servers started with `--api-key`.
///
/// A file rather than the key itself, because a session that has not loaded
/// this library yet lets any role `SHOW` a setting under its prefix.
pub static SERVER_API_KEY_FILE: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(None);

/// Per-request timeout for remote backend calls, in milliseconds.
/// Bounds the worst-case stall if a server wedges.
pub static REMOTE_TIMEOUT_MS: GucSetting<i32> = GucSetting::<i32>::new(30_000);

// ---------------------------------------------------------------------------
// Grid backend configuration
// ---------------------------------------------------------------------------

/// Grid discovery URL. Points to a larql-router or a seed server
/// that exposes `/v1/models` listing available models and their servers.
pub static GRID_URL: GucSetting<Option<CString>> = GucSetting::<Option<CString>>::new(None);

/// How often (seconds) to poll the grid for topology changes.
/// Default: 30 seconds.
pub static GRID_POLL_INTERVAL_SECS: GucSetting<i32> = GucSetting::<i32>::new(30);

/// Register all GUC parameters.
///
/// # Safety
///
/// Must be called exactly once, inside `_PG_init`.
pub unsafe fn init() {
    GucRegistry::define_string_guc(
        c"infer.default_model",
        c"Default model name for infer query functions.",
        c"When a query function omits the model parameter, this model is used. \
         Set with: SET infer.default_model = 'my_model';",
        &DEFAULT_MODEL,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.data_directory",
        c"Base directory for cached vindex files.",
        c"Relative to $PGDATA unless an absolute path. Default: 'infer'.",
        &DATA_DIRECTORY,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"infer.max_memory",
        c"Maximum memory (MB) for loaded vindexes per backend.",
        c"Used for LRU eviction. Default: 8192 (8 GB).",
        &MAX_MEMORY_MB,
        512,
        65536,
        GucContext::Sighup,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"infer.auto_download",
        c"Allow automatic HuggingFace downloads.",
        c"When true, infer_create_model may download models from HF.",
        &AUTO_DOWNLOAD,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_float_guc(
        c"infer.gate_threshold",
        c"Gate score threshold for describe()/implies().",
        c"0 (the default) keeps scores above a tenth of the query's best.",
        &GATE_THRESHOLD,
        0.0,
        1000.0,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"infer.describe_top_k",
        c"Top-K features per layer for describe().",
        c"Controls how many features per layer are examined. Default: 20.",
        &DESCRIBE_TOP_K,
        1,
        1000,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.walk_embed_mode",
        c"Embedding mode for walk(): 'average' or 'last'.",
        c"'last' uses the last token (matches LARQL); 'average' averages all tokens. Default: 'last'.",
        &WALK_EMBED_MODE,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.log_level",
        c"Tracing log level for pg_infer events.",
        c"Controls which events are emitted to PostgreSQL logs. \
         Valid: 'error', 'warn', 'info', 'debug', 'trace'. Default: 'info'. \
         Note: takes effect at extension load time only.",
        &LOG_LEVEL,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"infer.similarity_max_layers",
        c"Maximum layers to query in similar_to().",
        c"Query at most this many layers (sampled evenly). 0 = all layers. Default: 0.",
        &SIMILARITY_MAX_LAYERS,
        0,
        100,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"infer.parallel_similarity",
        c"Use parallel processing for similarity queries.",
        c"When true, query layers in parallel for 4-8x speedup. Default: false.",
        &PARALLEL_SIMILARITY,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.default_server_url",
        c"Fallback larql-server URL when a remote model omits server_url.",
        c"Example: 'http://localhost:8080'. Default: unset.",
        &DEFAULT_SERVER_URL,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.server_api_key_file",
        c"File holding the API key sent to remote and grid larql-servers.",
        c"Absolute path, readable by the PostgreSQL server. Default: unset.",
        &SERVER_API_KEY_FILE,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"infer.remote_timeout_ms",
        c"Per-request timeout for remote backend calls (ms).",
        c"Bounds worst-case stall if a server wedges. Default: 30000.",
        &REMOTE_TIMEOUT_MS,
        100,
        3_600_000,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"infer.grid_url",
        c"Grid discovery URL for dynamic model routing.",
        c"Points to a larql-router or seed server exposing /v1/models. Default: unset.",
        &GRID_URL,
        GucContext::Suset,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"infer.grid_poll_interval",
        c"Grid topology poll interval (seconds).",
        c"How often to refresh the grid's route table. Default: 30.",
        &GRID_POLL_INTERVAL_SECS,
        5,
        3600,
        GucContext::Suset,
        GucFlags::default(),
    );
}

// ---------------------------------------------------------------------------
// Convenience accessors
// ---------------------------------------------------------------------------

/// Return the configured log level string (default "info").
pub fn log_level() -> String {
    LOG_LEVEL
        .get()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "info".to_string())
}

/// Return the resolved default model name, or `None` if unset.
pub fn default_model() -> Option<String> {
    DEFAULT_MODEL
        .get()
        .map(|s| s.to_string_lossy().into_owned())
}

/// Return the configured data directory (never `None` in practice).
pub fn data_directory() -> String {
    DATA_DIRECTORY
        .get()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "infer".to_string())
}

/// Return the configured describe top-K value.
pub fn describe_top_k() -> usize {
    DESCRIBE_TOP_K.get() as usize
}

/// Return true if walk() should use last-token-only embedding.
pub fn walk_embed_mode_is_last() -> bool {
    WALK_EMBED_MODE
        .get()
        .map(|s| s.to_string_lossy() == "last")
        .unwrap_or(false)
}

/// Return the maximum layers to query in similar_to(). 0 = no limit.
pub fn similarity_max_layers() -> usize {
    SIMILARITY_MAX_LAYERS.get() as usize
}

/// Return true if parallel processing is enabled for similarity queries.
pub fn parallel_similarity() -> bool {
    PARALLEL_SIMILARITY.get()
}

// ---------------------------------------------------------------------------
// Remote backend accessors
// ---------------------------------------------------------------------------

/// Return the configured default server URL, or auto-detect a colocated
/// larql-server via well-known Unix socket paths.
pub fn default_server_url() -> Option<String> {
    DEFAULT_SERVER_URL
        .get()
        .map(|s| s.to_string_lossy().into_owned())
        .or_else(crate::backend::remote::detect_local_socket)
}

/// The API key for remote servers, or `None` when no file is configured.
pub fn server_api_key() -> Result<Option<String>, PgInferError> {
    let Some(path) = SERVER_API_KEY_FILE
        .get()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
    else {
        return Ok(None);
    };
    let key = std::fs::read_to_string(&path).map_err(|e| {
        PgInferError::Config(format!(
            "infer.server_api_key_file: cannot read {path}: {e}"
        ))
    })?;
    let key = key.trim();
    if key.is_empty() {
        return Err(PgInferError::Config(format!(
            "infer.server_api_key_file: {path} is empty"
        )));
    }
    Ok(Some(key.to_string()))
}

/// Remote request timeout as a `Duration`.
pub fn remote_timeout() -> std::time::Duration {
    std::time::Duration::from_millis(REMOTE_TIMEOUT_MS.get().max(100) as u64)
}

// ---------------------------------------------------------------------------
// Grid backend accessors
// ---------------------------------------------------------------------------

/// Return the configured grid URL, or `None` if unset.
pub fn grid_url() -> Option<String> {
    GRID_URL.get().map(|s| s.to_string_lossy().into_owned())
}

/// Return the grid poll interval as a `Duration`.
pub fn grid_poll_interval() -> std::time::Duration {
    std::time::Duration::from_secs(GRID_POLL_INTERVAL_SECS.get().max(5) as u64)
}
