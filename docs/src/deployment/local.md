# Local models

Each PostgreSQL session maps the vindex and scans it itself.

```sh
cp -r qwen-0.5b.vindex "$PGDATA/infer/"
```

```sql
CREATE EXTENSION pg_infer;
SELECT infer_create_model('qwen05b', 'qwen-0.5b.vindex');
SELECT * FROM describe('France', model => 'qwen05b');
```

The source is a path under `infer.data_directory`, or `hf://user/repo` for a
vindex published on Hugging Face.

## Memory

The gate vectors, embeddings, and feature metadata are mapped, so all sessions
share one copy in the page cache.  Each session's own memory is mostly the
parsed tokenizer.  See [Benchmarks](../performance/benchmarks.md) for measured
sizes.

A session loads the model on first use.  Long-lived connections, or a pooler,
pay that once.
