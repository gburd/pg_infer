# Remote models

One larql-server holds the model, and each PostgreSQL session is an HTTP
client.

```sh
larql-server /data/qwen-0.5b.vindex --port 8080
larql-server /data/qwen-0.5b.vindex --uds-path /run/larql.sock   # also TCP
```

```sql
SELECT infer_create_model_remote('qwen05b', 'http://localhost:8080');
SELECT infer_create_model_remote('qwen05b', 'uds:///run/larql.sock');
```

Registration contacts the server and records the model's dimensions.  Leave out
the URL to follow `infer.default_server_url`, wherever it points at the time.

## A server with several models

`larql-server --dir /data/vindexes` serves every vindex in a directory.  Name
the one to use, by the id or alias that `GET /v1/models` lists:

```sql
SELECT infer_create_model_remote('qwen', 'http://models:8080',
                                 server_model => 'qwen-0.5b-instruct');
-- Several at once, each registered under its own id:
SELECT infer_create_models_remote(ARRAY['alpha', 'beta'], 'http://models:8080');
```

## API keys

For a server started with `--api-key`, store the key in a file only PostgreSQL
can read, and point at it:

```sql
ALTER SYSTEM SET infer.server_api_key_file = '/etc/postgresql/larql.key';
SELECT pg_reload_conf();
```

pg_infer sends it as a bearer token to every remote and grid server.  Use
`https://` or a Unix socket, because plain HTTP carries the key in the clear.

## Queries that work well

- `describe_many(texts)` and `similar_to_many(texts, query)` send up to 16
  requests at a time, instead of one per row.
- `ORDER BY col <~> 'query'` sends two requests per row.  Filter first.

If any request of a batch fails, the call fails.

`infer_diff()` needs local models.  `similar_to()` returns 0.0 for texts with
no shared feature, where a local model returns `cosine - 1.0`.  The server
rounds scores to one decimal, so on small models many read 0.0, and `describe()`
keeps more weak edges than a local model does.

## Cancelling

Ctrl-C and `pg_cancel_backend()` stop a remote call within about 100 ms.
`infer.remote_timeout_ms` bounds each request.

## Checking a server

```sh
LARQL_SERVER=/usr/local/bin/larql-server LARQL_VINDEX=/data/qwen-0.5b.vindex \
  bash scripts/live_server_test.sh
```
