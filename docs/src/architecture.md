# Architecture

pg_infer answers questions about a transformer model from its weights alone,
without a forward pass.

## How a query works

Each layer of a transformer has thousands of features.  A feature has a gate
vector, which decides when it fires, and a down vector, which decides what it
writes.  A vindex stores the gate vectors, and for each feature the tokens its
down vector promotes.

`SELECT * FROM describe('France')` does this:

1. `src/registry.rs` finds the model in `infer.models` and loads its backend,
   once per session.
2. The text is tokenized and its token embeddings averaged.
3. For each layer, the dot product of that vector with every gate vector gives
   a score per feature.  The features with the largest absolute scores win.
4. Each winning feature's top token becomes a row.

`walk()` stops at step 3 for every layer, `nearest_to()` for one layer.
`similar_to()` runs step 3 for both texts and returns the strongest score they
share, or `cosine - 1.0` when they share no feature.

## Backends

`src/backend/mod.rs` defines the `Backend` trait.  A model uses one of three:

| Backend | Where the scan runs |
|---|---|
| local | in the PostgreSQL session, over the mapped files |
| remote | in a larql-server, over HTTP or a Unix socket |
| grid | in one of several larql-servers, chosen round-robin |

`infer()` needs a forward pass, which only larql-server can run.

## Crates

| Crate | Contents |
|---|---|
| `pg_infer` | SQL functions, settings, model registry, backends |
| `infer-vindex` | the vindex format: load, scan, extract, patch |
| `infer-compute` | matrix kernels |
| `infer-models` | model architectures and safetensors loading |
| `infer-client` | cancellable HTTP and Unix-socket client for larql-server |

## Files in a vindex

| File | Contents |
|---|---|
| `index.json` | dimensions, dtype, and the byte range of each layer |
| `gate_vectors.bin` | one row per feature, layer by layer, f32 or f16 |
| `down_meta.bin` | top tokens of each feature |
| `embeddings.bin` | token embedding matrix, f32 or f16 |
| `tokenizer.json` | Hugging Face tokenizer |

Loading checks the counts in `index.json` against fixed limits and against the
file sizes before allocating anything.  A failed allocation aborts the process,
which in PostgreSQL restarts the whole server.

Replace a vindex in use by renaming a new directory or new files into place.
Truncating a mapped file kills every session that touches the missing part.
