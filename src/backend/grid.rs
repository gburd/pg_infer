//! Grid-routed `Backend` implementation.
//!
//! A `GridBackend` represents a model registered with `backend='grid'`.
//! Rather than pointing at a single fixed server, it discovers available
//! servers from a grid discovery endpoint (`/v1/models`) and maintains a
//! route table that's refreshed in the background.  Queries are dispatched
//! round-robin to the available servers with zero resolution latency.
//!
//! The discovery endpoint is polled at `infer.grid_poll_interval` seconds
//! (default 30).  Each discovered server that hosts the target model gets
//! its own `RemoteBackend` (and thus its own `CancellableClient` + runtime
//! thread).  When a server disappears from the grid, its `RemoteBackend` is
//! dropped (which sends `Cmd::Shutdown` to clean up its runtime thread).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

use infer_client::{CancelToken, CancellableClient};

use crate::error::PgInferError;

use super::remote::{map_err, RemoteBackend, Tick};
use super::{
    Backend, CacheStats, Edge, ExplainedHit, FeatureMetaLite, FeatureRow, FeatureSnapshot, Hit,
    LayerInfo, Prediction, RelationRow,
};

/// A grid-routed backend: multiple servers behind round-robin dispatch.
pub struct GridBackend {
    /// Model ID used for routing / discovery filtering.
    model_id: String,
    /// Shared route table, updated by the poller thread.
    route_table: Arc<RwLock<RouteTable>>,
    /// Signal to stop the poller.
    stop: Arc<AtomicBool>,
    /// Handle to the background poller (joined on Drop).
    _poller: Option<JoinHandle<()>>,
}

struct RouteTable {
    /// Available servers for this model, with their backends.
    servers: Vec<ServerEntry>,
    /// Round-robin index.
    next: AtomicUsize,
}

struct ServerEntry {
    url: String,
    backend: RemoteBackend,
}

/// Response shape for `GET /v1/models`.
///
/// larql-server and larql-router both answer in the **OpenAI list**
/// shape, `{"object": "list", "data": [...]}`. This struct previously
/// read `{"models": [...]}`, which neither has ever sent; with
/// `#[serde(default)]` that produced an empty list rather than a parse
/// error, so grid registration failed with the misleading "grid has no
/// servers for model X" instead of a wire-format complaint.
///
/// `models` is still accepted as an alias so a future or third-party
/// discovery endpoint using that key keeps working.
#[derive(Debug, serde::Deserialize)]
struct ModelsResponse {
    #[serde(default, alias = "models")]
    data: Vec<ModelEntry>,
}

/// One entry from `/v1/models`.
///
/// Note what is *not* here: a per-model server URL. larql-router's
/// `/v1/models` reports only `{id, object, created, owned_by}` — it is a
/// proxy that fans `/v1/walk-ffn` out across shards itself, not a shard
/// directory. So `url`/`server` are read opportunistically (a seed
/// `larql-server` or a third-party registry may supply them) and the
/// grid falls back to the discovery URL itself when they are absent.
#[derive(Debug, serde::Deserialize)]
struct ModelEntry {
    #[serde(default)]
    model: String,
    #[serde(default, alias = "model_id")]
    id: String,
    #[serde(default)]
    url: String,
    #[serde(default, alias = "server_url")]
    server: String,
    #[serde(default)]
    aliases: Vec<String>,
}

/// Where to look for servers, and how to talk to them.
struct Discovery {
    model_id: String,
    grid_url: String,
    api_key: Option<String>,
    timeout: Duration,
}

impl GridBackend {
    /// Connect to the grid and start the background poller.
    ///
    /// Does an initial synchronous discovery so at least one server is
    /// available (or returns an error if the grid has no servers for this
    /// model).
    pub fn connect(
        model_id: &str,
        grid_url: &str,
        api_key: Option<String>,
        poll_interval: Duration,
        timeout: Duration,
    ) -> Result<Self, PgInferError> {
        let route_table = Arc::new(RwLock::new(RouteTable {
            servers: Vec::new(),
            next: AtomicUsize::new(0),
        }));
        let discovery = Discovery {
            model_id: model_id.to_string(),
            grid_url: grid_url.to_string(),
            api_key,
            timeout,
        };
        discovery.refresh(&route_table, crate::interrupt::pg_interrupt_tick)?;

        let stop = Arc::new(AtomicBool::new(false));
        let poller_table = Arc::clone(&route_table);
        let poller_stop = Arc::clone(&stop);
        let poller = std::thread::Builder::new()
            .name(format!("infer-grid-{model_id}"))
            .spawn(move || loop {
                std::thread::sleep(poll_interval);
                if poller_stop.load(Ordering::SeqCst) {
                    return;
                }
                // After a failure the old table keeps serving until the next
                // poll.  This thread must not touch PostgreSQL state, hence
                // the empty tick.
                let _ = discovery.refresh(&poller_table, || Ok(()));
            })
            .map_err(|e| PgInferError::Internal(format!("spawn grid poller: {e}")))?;

        Ok(Self {
            model_id: model_id.to_string(),
            route_table,
            stop,
            _poller: Some(poller),
        })
    }

    /// Get a reference to the next available backend (round-robin).
    fn with_server<F, R>(&self, f: F) -> Result<R, PgInferError>
    where
        F: FnOnce(&RemoteBackend) -> Result<R, PgInferError>,
    {
        let table = self
            .route_table
            .read()
            .map_err(|e| PgInferError::Internal(format!("route table lock: {e}")))?;

        if table.servers.is_empty() {
            return Err(PgInferError::Remote(format!(
                "no servers available for model '{}' in grid",
                self.model_id
            )));
        }

        let idx = table.next.fetch_add(1, Ordering::Relaxed) % table.servers.len();
        f(&table.servers[idx].backend)
    }
}

impl Drop for GridBackend {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Don't join — the poller will exit on its next poll_interval tick.
        // Joining here would block the PG backend if the poller is mid-sleep.
    }
}

// ── Discovery logic ──────────────────────────────────────────────────────────

impl Discovery {
    /// Bring `table` in line with the servers the grid lists now.  Fails when
    /// that leaves none to use.
    fn refresh(&self, table: &RwLock<RouteTable>, tick: Tick) -> Result<(), PgInferError> {
        let listed = self.listed_servers(tick)?;
        let lock_error = |e: String| PgInferError::Internal(format!("route table lock: {e}"));
        let known: BTreeSet<String> = table
            .read()
            .map_err(|e| lock_error(e.to_string()))?
            .servers
            .iter()
            .map(|s| s.url.clone())
            .collect();

        // Connect before taking the write lock.  Queries wait for that lock and
        // cannot be cancelled while they do.
        let mut added = Vec::new();
        let mut failure = None;
        for url in listed.difference(&known) {
            let model = Some(self.model_id.as_str());
            match RemoteBackend::connect(url, model, self.api_key.as_deref(), self.timeout, tick) {
                Ok(backend) => added.push(ServerEntry {
                    url: url.clone(),
                    backend,
                }),
                Err(e) => failure = Some(e),
            }
        }

        let mut table = table.write().map_err(|e| lock_error(e.to_string()))?;
        table.servers.retain(|s| listed.contains(&s.url));
        table.servers.extend(added);
        if !table.servers.is_empty() {
            return Ok(());
        }
        Err(failure.unwrap_or_else(|| {
            PgInferError::Remote(format!(
                "no servers found for model '{}' in grid at {}",
                self.model_id, self.grid_url
            ))
        }))
    }

    /// URLs the grid's `/v1/models` gives for this model.
    fn listed_servers(&self, tick: Tick) -> Result<BTreeSet<String>, PgInferError> {
        let failed = |e| match map_err(e) {
            PgInferError::Remote(e) => {
                PgInferError::Remote(format!("grid {}/v1/models: {e}", self.grid_url))
            }
            other => other,
        };
        let key = self.api_key.as_deref();
        let resp: ModelsResponse =
            CancellableClient::connect_with_key(&self.grid_url, key, self.timeout)
                .and_then(|c| c.get_json_with_tick("/v1/models", &CancelToken::new(), tick))
                .map_err(failed)?;

        Ok(resp
            .data
            .into_iter()
            .filter(|entry| {
                entry.model == self.model_id
                    || entry.id == self.model_id
                    || entry.aliases.contains(&self.model_id)
                    || entry.model.is_empty() && entry.id.is_empty()
            })
            .map(|entry| {
                // An entry without a URL means this endpoint serves the model.
                [entry.url, entry.server]
                    .into_iter()
                    .find(|url| !url.is_empty())
                    .unwrap_or_else(|| self.grid_url.clone())
            })
            .collect())
    }
}

// ── Backend trait implementation ─────────────────────────────────────────────

impl Backend for GridBackend {
    fn approx_resident_bytes(&self) -> usize {
        // Remote backends use negligible local memory.
        0
    }

    fn is_local(&self) -> bool {
        false
    }

    fn num_layers(&self) -> usize {
        self.with_server(|s| Ok(s.num_layers())).unwrap_or(0)
    }

    fn hidden_size(&self) -> usize {
        self.with_server(|s| Ok(s.hidden_size())).unwrap_or(0)
    }

    fn show_layers(&self) -> Result<Vec<LayerInfo>, PgInferError> {
        self.with_server(|s| s.show_layers())
    }

    fn describe(
        &self,
        entity: &str,
        explicit_threshold: Option<f64>,
    ) -> Result<Vec<Edge>, PgInferError> {
        self.with_server(|s| s.describe(entity, explicit_threshold))
    }

    /// Forwarded so the batch reaches `RemoteBackend::describe_many`'s
    /// pipelining. Without this override the trait default would loop
    /// `describe`, i.e. one round trip per entity — the exact cost the
    /// batch exists to avoid.
    ///
    /// The whole batch goes to one server rather than being split across
    /// the route table: every server hosts the same model here, so
    /// splitting buys nothing and would multiply connections.
    /// shortcut: one server per batch; revisit if a batch ever exceeds one server's useful
    /// concurrency, at which point chunking across servers is the fix.
    fn describe_many(
        &self,
        entities: &[String],
        explicit_threshold: Option<f64>,
    ) -> Result<Vec<Vec<Edge>>, PgInferError> {
        self.with_server(|s| s.describe_many(entities, explicit_threshold))
    }

    fn walk(&self, prompt: &str, top_k: usize) -> Result<Vec<Hit>, PgInferError> {
        self.with_server(|s| s.walk(prompt, top_k))
    }

    fn explain_walk(&self, prompt: &str, top_k: usize) -> Result<Vec<ExplainedHit>, PgInferError> {
        self.with_server(|s| s.explain_walk(prompt, top_k))
    }

    fn nearest_to(
        &self,
        entity: &str,
        layer: usize,
        top_k: usize,
    ) -> Result<Vec<Hit>, PgInferError> {
        self.with_server(|s| s.nearest_to(entity, layer, top_k))
    }

    fn similar_to(&self, a: &str, b: &str) -> Result<f64, PgInferError> {
        self.with_server(|s| s.similar_to(a, b))
    }

    fn similar_to_many(
        &self,
        candidates: &[String],
        query: &str,
    ) -> Result<Vec<f64>, PgInferError> {
        self.with_server(|s| s.similar_to_many(candidates, query))
    }

    fn implies(&self, subject: &str, object: &str) -> Result<bool, PgInferError> {
        self.with_server(|s| s.implies(subject, object))
    }

    fn infer(&self, prompt: &str, top_k: usize) -> Result<Vec<Prediction>, PgInferError> {
        self.with_server(|s| s.infer(prompt, top_k))
    }

    fn show_relations(&self) -> Result<Vec<RelationRow>, PgInferError> {
        self.with_server(|s| s.show_relations())
    }

    fn show_features(
        &self,
        _layer: usize,
        _filter: Option<&str>,
        _min_score: f32,
        _limit: usize,
    ) -> Result<Vec<FeatureRow>, PgInferError> {
        Err(PgInferError::RemoteUnsupported {
            operation: "show_features (grid backend)".into(),
        })
    }

    fn snapshot_features(
        &self,
        _layer_filter: Option<i32>,
    ) -> Result<Vec<FeatureSnapshot>, PgInferError> {
        Err(PgInferError::RemoteUnsupported {
            operation: "infer_diff (grid backend)".into(),
        })
    }

    fn feature_meta_at(&self, _layer: usize, _feature: usize) -> Option<FeatureMetaLite> {
        None
    }

    fn warmup(
        &self,
        layers: Option<&[usize]>,
    ) -> Result<Option<infer_client::WarmupResponse>, PgInferError> {
        self.with_server(|s| s.warmup(layers))
    }

    fn cache_stats(&self) -> Result<Option<CacheStats>, PgInferError> {
        self.with_server(|s| s.cache_stats())
    }
}
