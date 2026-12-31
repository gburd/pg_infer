# Deployment overview

| | Runs the scan | Use it for |
|---|---|---|
| [Local](local.md) | each PostgreSQL session | one host, few sessions |
| [Remote](remote.md) | one larql-server | many sessions, `infer()` |
| [Grid](grid.md) | several larql-servers | more throughput than one server gives |

larql-server is a separate program:

```sh
git clone https://github.com/chrishayuk/larql && cd larql
cargo build --release -p larql-server
```

## Permissions

`infer_create_model()`, `infer_create_model_remote()`,
`infer_create_models_remote()`, `infer_create_model_grid()`, and
`infer_drop_model()` belong to the extension owner.  They make the server read
files, download, or connect to a URL, so grant them with care.

They also write `infer.models` as the calling role, which therefore needs
`INSERT` and `UPDATE` on it.  A role with either privilege can go around the
checks: it can point a model at any directory, and it can send the key in
`infer.server_api_key_file` to a server of its own.  Treat both as trusted.

Query functions are open, but they look the model up as the calling role:

```sql
GRANT USAGE ON SCHEMA infer TO app;
GRANT SELECT ON infer.models TO app;
```

Set `infer.auto_download = off` where models should only come from disk.
