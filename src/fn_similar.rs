use std::collections::HashMap;

use ndarray::Array1;
use pgrx::prelude::*;

use crate::error::PgInferError;
use crate::registry;

/// Semantic similarity between two texts using the model's internal
/// representation.
///
/// Returns an UNNORMALISED, MODEL-DEPENDENT magnitude: higher means more
/// similar, but it is not a probability and has no fixed upper bound.  The
/// sign tells you which kind of evidence it rests on:
///
/// - **Positive** -- the two inputs activate at least one gate feature in
///   common, and the result is the strongest such shared activation, on the
///   same open-ended scale as `gate_score` elsewhere.  The range depends on
///   the model: a Gemma-class vindex lands around 20--45, BitNet b1.58
///   reaches 300+.
/// - **Zero or negative** -- the model's features connect the two inputs
///   nowhere, so there is no gate magnitude to report and the result falls
///   back to `cosine - 1.0`, in `[-2, 0]`.  That band sits entirely below
///   the positive one, so a gate-backed match always outranks a
///   cosine-only one, and cosine ordering is preserved within the band.
///
/// A sign change is therefore meaningful: it marks the point where the
/// model stopped recognising a connection.  Treat a negative score as "no
/// learned association, here is the raw geometry instead".
///
/// NB: thresholds do not transfer between models, because the positive band
/// is scaled by the model's own gate magnitudes.  Compare scores only
/// against others from the same model.  [`similar_to_many`] ranks candidates
/// against one query and is the better tool when a caller wants a comparison.
///
/// ```sql
/// SELECT similar_to('France', 'Paris');        -- positive, shares features
/// SELECT similar_to('France', 'banana');       -- likely negative
/// -- Require a real learned association, not just embedding geometry:
/// SELECT * FROM products WHERE similar_to(category, 'AI') > 0;
/// -- 15.0 is a Gemma-class figure; calibrate per model rather than
/// -- copying it.
/// SELECT * FROM products
///     WHERE similar_to(category, 'AI') > 15.0;
/// ```
#[pg_extern(stable, parallel_safe)]
#[tracing::instrument(skip_all, fields(model = model.unwrap_or("default")))]
fn similar_to(
    a: Option<&str>,
    b: Option<&str>,
    model: default!(Option<&str>, "NULL"),
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let (Some(a), Some(b)) = (a, b) else {
        return Ok(None);
    };
    let model_name = registry::resolve_model_name(model)?;
    let score = registry::with_backend(&model_name, |backend| backend.similar_to(a, b))?;
    Ok(Some(score))
}

/// Bulk variant of [`similar_to`]: returns one score per candidate.
///
/// On the remote backend, all walks are issued in a single concurrent
/// batch (one HTTP/2 multiplexed round-trip or one UDS fan-out), so a
/// 20-candidate ranking is one network wait instead of 20.  The mmap
/// backend scans the model once for the query and once per candidate, half
/// the work of calling [`similar_to`] for each.
///
/// ```sql
/// SELECT id, score
///   FROM (
///     SELECT id, unnest(similar_to_many(
///       (SELECT array_agg(name) FROM products WHERE category = 'AI'),
///       'large language model'
///     )) AS score
///     FROM products WHERE category = 'AI'
///   ) t
///   ORDER BY score DESC LIMIT 5;
/// ```
#[pg_extern(stable, parallel_safe)]
#[tracing::instrument(skip_all, fields(model = model.unwrap_or("default")))]
fn similar_to_many(
    candidates: Option<Vec<Option<String>>>,
    query: Option<&str>,
    model: default!(Option<&str>, "NULL"),
) -> Result<Option<Vec<Option<f64>>>, Box<dyn std::error::Error>> {
    let (Some(candidates), Some(query)) = (candidates, query) else {
        return Ok(None);
    };
    let model_name = registry::resolve_model_name(model)?;

    // NULL candidates get NULL scores; keep positional correspondence so
    // the array can be unnested next to the original table.
    let mut non_null: Vec<String> = Vec::with_capacity(candidates.len());
    let mut is_null: Vec<bool> = Vec::with_capacity(candidates.len());
    for c in &candidates {
        match c {
            Some(s) => {
                is_null.push(false);
                non_null.push(s.clone());
            }
            None => is_null.push(true),
        }
    }

    let scores = registry::with_backend(&model_name, |backend| {
        backend.similar_to_many(&non_null, query)
    })?;

    // Re-interleave NULLs.
    let mut out = Vec::with_capacity(candidates.len());
    let mut score_iter = scores.into_iter();
    for nullish in is_null {
        if nullish {
            out.push(None);
        } else {
            out.push(score_iter.next());
        }
    }
    Ok(Some(out))
}

/// Gate features kept per layer when comparing two texts.
const SIMILARITY_TOP_K: usize = 50;

/// What one text activates: its embedding, and its strongest gate features at
/// each compared layer.
pub(crate) struct Activations {
    embedding: Array1<f32>,
    layers: Vec<HashMap<usize, f32>>,
}

/// Scan the model for one text.  This is the expensive half of a comparison,
/// so a caller scoring many texts against one query scans the query once.
pub(crate) fn activations(
    handle: &registry::ModelHandle,
    text: &str,
) -> Result<Activations, PgInferError> {
    // Once per text, so similar_to_many() can be cancelled between candidates.
    crate::interrupt::raise_if_pending();
    let embedding = embed_text(handle, text)?;
    let num_layers = handle.config.num_layers;
    let max_layers = crate::gucs::similarity_max_layers();
    let sampled: Vec<usize> = if max_layers > 0 && num_layers > max_layers {
        (0..max_layers)
            .map(|i| i * num_layers / max_layers)
            .collect()
    } else {
        (0..num_layers).collect()
    };

    let scan = |&layer: &usize| -> HashMap<usize, f32> {
        handle
            .gate_knn(layer, &embedding, SIMILARITY_TOP_K)
            .into_iter()
            .collect()
    };
    let layers = if crate::gucs::parallel_similarity() {
        use rayon::prelude::*;
        sampled.par_iter().map(scan).collect()
    } else {
        sampled.iter().map(scan).collect()
    };
    Ok(Activations { embedding, layers })
}

/// The strongest gate feature both texts activate, or `cosine - 1.0` when they
/// share none.
///
/// A shared feature means the model's own learned features connect the texts;
/// a bare cosine only says their raw embeddings point a similar way, which is
/// weaker evidence.  Gate scores here are above zero and `cosine - 1.0` is in
/// [-2, 0], so the two bands never interleave.
pub(crate) fn compare(a: &Activations, b: &Activations) -> f64 {
    let mut strongest = 0.0f32;
    for (layer_a, layer_b) in a.layers.iter().zip(&b.layers) {
        for (feature, score_a) in layer_a {
            if let Some(score_b) = layer_b.get(feature) {
                strongest = strongest.max(score_a.min(*score_b));
            }
        }
    }
    if strongest > 0.0 {
        strongest as f64
    } else {
        cosine_similarity(&a.embedding, &b.embedding) - 1.0
    }
}

/// Convert a similarity score to a distance value for `<~>`.
///
/// Strictly decreasing in `score` across the whole range a score can take:
/// ordering by distance ascending has to equal ordering by score descending,
/// or `ORDER BY ... <~> ...` returns rows in the wrong order.
///
/// `1 / (3 + score)` rather than the earlier `1 / (1 + score)` because
/// [`compare`]'s no-shared-feature fallback now returns
/// `cosine - 1.0`, i.e. down to -2.  The old form had its pole at -1, inside
/// that range: it went to infinity there and NEGATIVE below, which would have
/// inverted the order for the most dissimilar pairs.  Moving the pole to -3
/// keeps the result finite and positive for every score >= -2, and the
/// branch that mapped `score <= 0` to `f64::MAX` is gone -- it collapsed
/// every fallback row to one distance and threw away their ordering.
///
/// Scores above zero land in `(0, 1/3)` and fallback scores in `[1/3, 1]`,
/// so a gate-backed match always sorts ahead of a cosine-only one.
pub(crate) fn score_to_distance(score: f64) -> f64 {
    1.0 / (3.0 + score)
}

/// Distance function for the `<~>` operator (lower = more similar).
#[pg_extern(stable, parallel_safe)]
fn infer_distance(a: &str, b: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let model_name = registry::resolve_model_name(None)?;
    let score = registry::with_backend(&model_name, |backend| backend.similar_to(a, b))?;

    Ok(score_to_distance(score))
}

/// Raw similarity score for the `<~` operator (higher = more similar).
///
/// Complement to `<~>` (distance).  Useful for `WHERE col <~ 'query' > threshold`
/// patterns where you want to filter by similarity rather than sort by distance.
#[pg_extern(stable, parallel_safe)]
fn infer_similarity(a: &str, b: &str) -> Result<f64, Box<dyn std::error::Error>> {
    let model_name = registry::resolve_model_name(None)?;
    let score = registry::with_backend(&model_name, |backend| backend.similar_to(a, b))?;
    Ok(score)
}

// Without a high COST the planner assumes these are as cheap as `=` and will
// evaluate them for rows a cheaper filter would have removed.
extension_sql!(
    r#"
-- Distance operator (lower = more similar).  Used with ORDER BY + LIMIT.
CREATE OPERATOR <~> (
    LEFTARG  = text,
    RIGHTARG = text,
    FUNCTION = infer_distance,
    COMMUTATOR = <~>
);

-- Similarity score operator (higher = more similar).
-- Used with WHERE filters: WHERE col <~ 'query' > 15.0
CREATE OPERATOR <~ (
    LEFTARG  = text,
    RIGHTARG = text,
    FUNCTION = infer_similarity,
    COMMUTATOR = <~
);

ALTER FUNCTION infer_distance(text, text) COST 10000;
ALTER FUNCTION infer_similarity(text, text) COST 10000;
ALTER FUNCTION similar_to(text, text, text) COST 10000;
"#,
    name = "infer_similarity_operators",
    requires = [infer_distance, infer_similarity, similar_to],
);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Embed a text string into a single vector by averaging token embeddings.
pub(crate) fn embed_text(
    handle: &registry::ModelHandle,
    text: &str,
) -> Result<Array1<f32>, PgInferError> {
    let encoding = handle
        .tokenizer
        .encode(text, false)
        .map_err(|e| PgInferError::Tokenize(e.to_string()))?;
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();

    if token_ids.is_empty() {
        return Err(PgInferError::EmptyPrompt);
    }

    let mut sum = Array1::<f32>::zeros(handle.config.hidden_size);
    for &tok in &token_ids {
        sum += &handle.embed_token(tok)?;
    }
    Ok(sum / token_ids.len() as f32)
}

/// Cosine similarity between two 1-D vectors.
pub(crate) fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f64 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        (dot / (norm_a * norm_b)) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::score_to_distance;

    /// The smallest and largest scores each branch can emit.
    ///
    /// The gate branch is open-ended above and strictly positive; the
    /// fallback is `cosine - 1.0` for a cosine in [-1, 1], so [-2, 0].
    const GATE: &[f64] = &[0.001, 3.0, 25.0, 332.8, 1.0e6];
    const FALLBACK: &[f64] = &[0.0, -0.01, -0.05, -0.5, -1.0, -2.0];

    #[test]
    fn distance_is_finite_and_positive_over_the_whole_range() {
        for &s in GATE.iter().chain(FALLBACK) {
            let d = score_to_distance(s);
            assert!(
                d.is_finite() && d > 0.0,
                "score {s} gave a distance of {d}; `<~>` needs a finite \
                 positive distance for every score"
            );
        }
    }

    #[test]
    fn distance_ascending_equals_score_descending() {
        let mut scores: Vec<f64> = GATE.iter().chain(FALLBACK).copied().collect();
        scores.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let mut by_distance = scores.clone();
        by_distance.sort_by(|a, b| {
            score_to_distance(*a)
                .partial_cmp(&score_to_distance(*b))
                .unwrap()
        });
        assert_eq!(
            scores, by_distance,
            "ordering by distance ascending must match score descending"
        );
    }

    /// The bug this replaced: `cosine * 10.0` let a cosine-only pair outrank
    /// a weaker-but-real gate match, so the branch decided the ranking.
    #[test]
    fn every_gate_score_outranks_every_fallback_score() {
        let weakest_gate = GATE.iter().copied().fold(f64::MAX, f64::min);
        let strongest_fallback = FALLBACK.iter().copied().fold(f64::MIN, f64::max);
        assert!(
            weakest_gate > strongest_fallback,
            "the weakest gate score ({weakest_gate}) must still beat the \
             strongest fallback ({strongest_fallback})"
        );
        // And the same ordering must survive the distance mapping.
        assert!(score_to_distance(weakest_gate) < score_to_distance(strongest_fallback));
    }

    #[test]
    fn fallback_preserves_cosine_ordering() {
        // Within the fallback band, a higher cosine must still rank higher;
        // the old `score <= 0 -> f64::MAX` branch collapsed all of these.
        let cosines = [1.0, 0.99, 0.5, 0.0, -1.0];
        let distances: Vec<f64> = cosines.iter().map(|c| score_to_distance(c - 1.0)).collect();
        for w in distances.windows(2) {
            assert!(
                w[0] < w[1],
                "a higher cosine must give a smaller distance: {w:?}"
            );
        }
    }
}
