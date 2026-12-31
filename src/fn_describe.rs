use std::collections::HashMap;

use pgrx::prelude::*;

use crate::error::PgInferError;
use crate::fn_similar;
use crate::gucs;
use crate::helpers;
use crate::registry;

/// Return relationships the model knows about an entity.
///
/// Walks the vindex gate vectors using the entity's embedding as a query,
/// collects activated features, deduplicates by target token, and returns
/// edges ranked by gate score.
///
/// The `threshold` parameter controls the minimum gate score for a feature
/// to be included.  When omitted (or set to 0), an adaptive threshold is
/// used: `max_score × 0.1`, where `max_score` is the highest activation
/// observed across all layers for this query.  The `infer.gate_threshold`
/// GUC provides a session-level default.
///
/// ```sql
/// SELECT * FROM describe('France');
/// SELECT * FROM describe('Einstein', model => 'llama3_8b');
/// SELECT * FROM describe('France', threshold => 0.01);
/// ```
#[pg_extern(stable, parallel_safe)]
#[tracing::instrument(skip_all, fields(entity = entity, model = model.unwrap_or("default")))]
fn describe(
    entity: Option<&str>,
    model: default!(Option<&str>, "NULL"),
    threshold: default!(Option<f64>, "NULL"),
) -> Result<
    TableIterator<
        'static,
        (
            name!(relation, String),
            name!(target, String),
            name!(gate_score, f64),
            name!(layer, i32),
        ),
    >,
    Box<dyn std::error::Error>,
> {
    let Some(entity) = entity else {
        return Ok(TableIterator::new(Vec::new()));
    };
    let model_name = registry::resolve_model_name(model)?;

    let rows = registry::with_backend(&model_name, |backend| {
        let raw = backend.describe(entity, threshold)?;
        Ok(raw
            .into_iter()
            .map(|e| (e.relation, e.target, e.gate_score, e.layer))
            .collect::<Vec<_>>())
    })?;

    Ok(TableIterator::new(rows))
}

/// Mmap-backed describe.  Lifted from the old `describe_impl` so the
/// `MmapBackend` trait impl can call it.  Returns rich `Edge` records.
pub(crate) fn mmap_describe(
    handle: &registry::ModelHandle,
    entity: &str,
    explicit_threshold: Option<f64>,
) -> Result<Vec<crate::backend::Edge>, PgInferError> {
    // Once per entity, so describe_many() can be cancelled between them.
    crate::interrupt::raise_if_pending();
    let entity_lower = entity.to_lowercase();

    // 1. Build query vector using the shared embedding strategy (mean-pool
    //    for multi-token, direct lookup for single-token, no special tokens).
    let query = fn_similar::embed_text(handle, entity)?;

    // 2. Walk all layers, collect raw hits first (we need them to compute
    //    the adaptive threshold before filtering).
    let top_k_per_layer = crate::gucs::describe_top_k();
    let num_layers = handle.config.num_layers;

    // Collect all (layer, feature_idx, gate_score) tuples.
    let mut all_hits: Vec<(usize, usize, f32)> = Vec::new();
    for layer in 0..num_layers {
        let hits = handle.gate_knn(layer, &query, top_k_per_layer);
        for (feature_idx, gate_score) in hits {
            all_hits.push((layer, feature_idx, gate_score));
        }
    }

    // 3. Determine effective threshold.
    let gate_threshold = resolve_threshold(explicit_threshold, &all_hits);

    // 4. Filter and accumulate edges by target token.
    // Map: lowercased target → (original target, best gate score, best layer, count, secondaries)
    let mut edges: HashMap<String, (String, f32, usize, usize, Vec<String>)> = HashMap::new();

    for &(layer, feature_idx, gate_score) in &all_hits {
        if gate_score < gate_threshold {
            continue;
        }
        let meta = match handle.feature_meta(layer, feature_idx) {
            Some(m) => m,
            None => continue,
        };

        let tok = &meta.top_token;

        // Skip non-content tokens and self-references.
        if !helpers::is_content_token(tok) {
            continue;
        }
        if tok.to_lowercase() == entity_lower {
            continue;
        }

        // Coherence filter: check that at least one secondary token is
        // also a content word.  This matches LARQL describe.rs:424-448.
        // Exclude secondaries matching the primary token or the query entity.
        let coherent_secondaries: Vec<String> = meta
            .top_k
            .iter()
            .filter(|e| {
                e.logit > 0.0
                    && e.token.to_lowercase() != tok.to_lowercase()
                    && e.token.to_lowercase() != entity_lower
            })
            .take(5)
            .filter(|e| helpers::is_content_token(&e.token))
            .map(|e| e.token.clone())
            .collect();

        if coherent_secondaries.is_empty() && gate_score < 20.0 {
            // No coherent secondary tokens and gate score is weak —
            // skip this edge.  Strong scores (≥ 20.0) are accepted on
            // the primary token alone.
            continue;
        }

        let key = tok.to_lowercase();
        let entry = edges
            .entry(key)
            .or_insert_with(|| (tok.clone(), 0.0, layer, 0, Vec::new()));

        if gate_score > entry.1 {
            entry.1 = gate_score;
            entry.2 = layer;
            entry.4 = coherent_secondaries;
        }
        entry.3 += 1;
    }

    // 5. Rank by gate score descending and format output.
    let mut ranked: Vec<_> = edges.into_values().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let results: Vec<crate::backend::Edge> = ranked
        .into_iter()
        .map(|(target, score, layer, _count, secondaries)| {
            let sec_refs: Vec<&str> = secondaries.iter().map(|s| s.as_str()).collect();
            let relation = crate::relation_classify::classify_relation(
                layer, num_layers, &target, score, &sec_refs,
            );
            crate::backend::Edge {
                relation: relation.to_string(),
                target,
                gate_score: score as f64,
                layer: layer as i32,
            }
        })
        .collect();

    Ok(results)
}

/// Return all layer activations for an entity without deduplication.
///
/// Unlike `describe()` which deduplicates by target token and reports only
/// the best-scoring layer, this function preserves the per-layer breakdown.
/// Useful for debugging which layers contribute to a given relationship.
///
/// ```sql
/// SELECT * FROM describe_layers('France');
/// SELECT * FROM describe_layers('Einstein', model => 'llama3_8b', threshold => 0.01);
/// ```
#[pg_extern(stable, parallel_safe)]
#[tracing::instrument(skip_all, fields(model = model.unwrap_or("default")))]
fn describe_layers(
    entity: Option<&str>,
    model: default!(Option<&str>, "NULL"),
    threshold: default!(Option<f64>, "NULL"),
) -> Result<
    TableIterator<
        'static,
        (
            name!(layer, i32),
            name!(feature, i32),
            name!(target, String),
            name!(gate_score, f64),
            name!(also, String),
        ),
    >,
    Box<dyn std::error::Error>,
> {
    let Some(entity) = entity else {
        return Ok(TableIterator::new(Vec::new()));
    };
    let model_name = registry::resolve_model_name(model)?;

    let rows = registry::with_backend(&model_name, |backend| {
        let hits = backend.describe_layers(entity, threshold)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.layer, h.feature, h.target, h.gate_score, h.also))
            .collect::<Vec<_>>())
    })?;

    Ok(TableIterator::new(rows))
}

/// Mmap-backed describe_layers: returns all per-layer activations without dedup.
pub(crate) fn mmap_describe_layers(
    handle: &registry::ModelHandle,
    entity: &str,
    explicit_threshold: Option<f64>,
) -> Result<Vec<crate::backend::LayerHit>, PgInferError> {
    let entity_lower = entity.to_lowercase();

    // Build query vector using the shared embedding strategy.
    let query = fn_similar::embed_text(handle, entity)?;

    // Walk all layers, collect raw hits.
    let top_k_per_layer = crate::gucs::describe_top_k();
    let num_layers = handle.config.num_layers;

    let mut all_hits: Vec<(usize, usize, f32)> = Vec::new();
    for layer in 0..num_layers {
        let hits = handle.gate_knn(layer, &query, top_k_per_layer);
        for (feature_idx, gate_score) in hits {
            all_hits.push((layer, feature_idx, gate_score));
        }
    }

    // Determine effective threshold.
    let gate_threshold = resolve_threshold(explicit_threshold, &all_hits);

    // Filter and format results — no deduplication.
    let mut results = Vec::new();

    for &(layer, feature_idx, gate_score) in &all_hits {
        if gate_score < gate_threshold {
            continue;
        }
        let meta = match handle.feature_meta(layer, feature_idx) {
            Some(m) => m,
            None => continue,
        };

        let tok = &meta.top_token;

        // Skip non-content tokens and self-references.
        if !helpers::is_content_token(tok) {
            continue;
        }
        if tok.to_lowercase() == entity_lower {
            continue;
        }

        // Build secondary tokens string.
        let also: String = meta
            .top_k
            .iter()
            .filter(|e| {
                e.logit > 0.0
                    && e.token.to_lowercase() != tok.to_lowercase()
                    && e.token.to_lowercase() != entity_lower
                    && helpers::is_readable_token(&e.token)
            })
            .take(3)
            .map(|e| e.token.clone())
            .collect::<Vec<_>>()
            .join(", ");

        results.push(crate::backend::LayerHit {
            layer: layer as i32,
            feature: feature_idx as i32,
            target: tok.clone(),
            gate_score: gate_score as f64,
            also,
        });
    }

    // Sort by gate score descending.
    results.sort_by(|a, b| {
        b.gate_score
            .partial_cmp(&a.gate_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(results)
}

/// The threshold a caller fixed, by argument or else by
/// `infer.gate_threshold`.  `None` means adaptive.
pub(crate) fn fixed_threshold(explicit: Option<f64>) -> Option<f32> {
    explicit
        .filter(|t| *t > 0.0)
        .or_else(|| Some(gucs::GATE_THRESHOLD.get()).filter(|t| *t > 0.0))
        .map(|t| t as f32)
}

/// The adaptive threshold: a tenth of the best score.
pub(crate) fn adaptive_threshold(scores: impl Iterator<Item = f32>) -> f32 {
    scores.fold(0.0, f32::max) * 0.1
}

fn resolve_threshold(explicit: Option<f64>, hits: &[(usize, usize, f32)]) -> f32 {
    fixed_threshold(explicit).unwrap_or_else(|| adaptive_threshold(hits.iter().map(|h| h.2)))
}

/// Describe many entities in one call, pipelined.
///
/// The join-shaped form of [`describe`]. `describe()` is per-entity work
/// with a fixed per-call latency, and PostgreSQL evaluates a set-returning
/// function once per row, so
///
/// ```sql
/// SELECT p.sku, d.* FROM products p, describe(p.title) d;   -- N round trips
/// ```
///
/// pays that latency once per row, sequentially. This issues them
/// concurrently over one connection instead:
///
/// ```sql
/// SELECT * FROM describe_many(ARRAY(SELECT title FROM products LIMIT 100));
/// ```
///
/// The extra `entity` column identifies which input each edge came from, so
/// the result joins back:
///
/// ```sql
/// WITH d AS (SELECT * FROM describe_many(ARRAY(SELECT title FROM products)))
/// SELECT p.sku, d.relation, d.target
///   FROM products p JOIN d ON d.entity = p.title;
/// ```
///
/// Against a local backend this is exactly a loop — the work is already
/// in-process and there is no round trip to amortise. The gain is on
/// remote and grid backends.
#[pg_extern(stable, parallel_safe)]
#[tracing::instrument(skip_all, fields(model = model.unwrap_or("default")))]
fn describe_many(
    entities: Option<Vec<Option<String>>>,
    model: default!(Option<&str>, "NULL"),
    threshold: default!(Option<f64>, "NULL"),
) -> Result<
    TableIterator<
        'static,
        (
            name!(entity, String),
            name!(relation, String),
            name!(target, String),
            name!(gate_score, f64),
            name!(layer, i32),
        ),
    >,
    Box<dyn std::error::Error>,
> {
    let entities: Vec<String> = entities.into_iter().flatten().flatten().collect();
    if entities.is_empty() {
        return Ok(TableIterator::new(Vec::new()));
    }
    let model_name = registry::resolve_model_name(model)?;

    let per_entity = registry::with_backend(&model_name, |backend| {
        backend.describe_many(&entities, threshold)
    })?;

    // Flatten, tagging each edge with the entity it came from. The
    // backend contract guarantees one result per input in input order,
    // so zip is safe; it checks that rather than assuming it.
    if per_entity.len() != entities.len() {
        return Err(format!(
            "backend returned {} result sets for {} entities",
            per_entity.len(),
            entities.len()
        )
        .into());
    }
    let mut rows = Vec::new();
    for (entity, edges) in entities.into_iter().zip(per_entity) {
        for e in edges {
            rows.push((entity.clone(), e.relation, e.target, e.gate_score, e.layer));
        }
    }

    Ok(TableIterator::new(rows))
}
