//! `nearest_to()` — single-layer gate KNN probe.
//!
//! Implements LARQL's `SELECT ... NEAREST TO <entity> AT LAYER <n>`.

use pgrx::prelude::*;

use crate::error::PgInferError;
use crate::helpers;
use crate::registry;

/// Probe a single layer's gate vectors for the nearest features to an entity.
///
/// Returns raw results — no filtering, no dedup.  This is a low-level
/// diagnostic tool for exploring what a specific layer encodes.
///
/// ```sql
/// SELECT * FROM nearest_to('France', layer => 20, top => 20);
/// SELECT * FROM nearest_to('France', layer => 20, model => 'llama8b');
/// ```
#[pg_extern(stable, parallel_safe)]
fn nearest_to(
    entity: Option<&str>,
    layer: i32,
    top: default!(Option<i32>, "NULL"),
    model: default!(Option<&str>, "NULL"),
) -> Result<
    TableIterator<
        'static,
        (
            name!(feature, i32),
            name!(token, String),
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
    let top_k = helpers::row_limit(top, 20)?;
    let layer_idx = layer as usize;

    let rows = registry::with_backend(&model_name, |backend| {
        let hits = backend.nearest_to(entity, layer_idx, top_k)?;
        Ok(hits
            .into_iter()
            .map(|h| (h.feature, h.concept, h.gate_score, h.also))
            .collect::<Vec<_>>())
    })?;

    Ok(TableIterator::new(rows))
}

pub(crate) fn mmap_nearest_to(
    handle: &registry::ModelHandle,
    entity: &str,
    layer: usize,
    top_k: usize,
) -> Result<Vec<crate::backend::Hit>, PgInferError> {
    if layer >= handle.config.num_layers {
        return Err(PgInferError::Internal(format!(
            "layer {} out of range (model has {} layers)",
            layer, handle.config.num_layers
        )));
    }

    // 1. Embed the entity.
    let query = crate::fn_similar::embed_text(handle, entity)?;

    // 2. gate_knn at the specified layer.
    let hits = handle.gate_knn(layer, &query, top_k);

    // 3. Build result rows with secondary token info.
    let mut results = Vec::with_capacity(hits.len());
    for (feature_idx, gate_score) in hits {
        let meta = match handle.feature_meta(layer, feature_idx) {
            Some(m) => m,
            None => continue,
        };

        // "also" column: top 3 readable secondary tokens with positive logit.
        let also: String = meta
            .top_k
            .iter()
            .filter(|e| e.logit > 0.0 && helpers::is_readable_token(&e.token))
            .take(3)
            .map(|e| e.token.clone())
            .collect::<Vec<_>>()
            .join(", ");

        results.push(crate::backend::Hit {
            layer: layer as i32,
            feature: feature_idx as i32,
            gate_score: gate_score as f64,
            concept: meta.top_token,
            also,
        });
    }

    Ok(results)
}
