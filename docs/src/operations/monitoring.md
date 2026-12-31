# Monitoring

```sql
SELECT * FROM infer_models();                  -- registered models
SELECT * FROM infer_stats();                   -- this session's model cache
SELECT * FROM infer_server_stats('qwen05b');   -- a remote server's KV cache
SELECT * FROM infer_show_layers('qwen05b') LIMIT 1;  -- does the model answer?
```

`infer_server_stats()` returns no row for local models, and for servers that
report no cache.

## larql-server

```sh
curl http://localhost:8080/v1/health       # {"status":"ok"}; needs no API key
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/stats        # single-model servers
```

A request that exceeds `infer.remote_timeout_ms` raises an ERROR, so slow
servers show up in the PostgreSQL log.
