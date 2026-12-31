use pgrx::prelude::*;

use crate::registry;

/// Run a full forward pass on the prompt and return the top-K predicted
/// next tokens with their probabilities.
///
/// The model must be registered against a larql-server (`remote` or `grid`).
/// The extension reads local vindexes but does not run forward passes itself,
/// so a local model is refused.
///
/// ```sql
/// SELECT * FROM infer('The capital of France is', top => 5);
/// SELECT * FROM infer('Product category:', top => 3, model => 'gemma4b');
/// ```
#[pg_extern]
#[tracing::instrument(skip_all, fields(top_k = top, model = model.unwrap_or("default")))]
fn infer(
    prompt: Option<&str>,
    top: default!(Option<i32>, "NULL"),
    model: default!(Option<&str>, "NULL"),
) -> Result<
    TableIterator<
        'static,
        (
            name!(token, String),
            name!(probability, f64),
            name!(rank, i32),
        ),
    >,
    Box<dyn std::error::Error>,
> {
    let Some(prompt) = prompt else {
        return Ok(TableIterator::new(Vec::new()));
    };
    let model_name = registry::resolve_model_name(model)?;
    let top_k = crate::helpers::row_limit(top, 5)?;

    let rows = registry::with_backend(&model_name, |backend| {
        let preds = backend.infer(prompt, top_k)?;
        Ok(preds
            .into_iter()
            .map(|p| (p.token, p.probability, p.rank))
            .collect::<Vec<_>>())
    })?;

    Ok(TableIterator::new(rows))
}
