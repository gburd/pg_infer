# Grid models

A grid model spreads queries over several larql-servers that hold the same
model.  Each query goes to one server, in turn.

```sql
SET infer.grid_url = 'http://seed:8080';
SELECT infer_create_model_grid('qwen', 'qwen-0.5b-instruct');
```

pg_infer asks `GET {grid_url}/v1/models` which servers have the model:

- An entry with a `url` or `server` field names a server.
- An entry without one means the discovery endpoint serves the model itself.

larql-server lists its own models without URLs, so pointing `infer.grid_url` at
one gives a grid of one server.  To list several, serve the document yourself:

```json
{"object": "list", "data": [
  {"id": "qwen-0.5b-instruct", "url": "http://host-a:8080"},
  {"id": "qwen-0.5b-instruct", "url": "http://host-b:8080"}
]}
```

The list is read again every `infer.grid_poll_interval` seconds.  A query that
fails is not retried on another server.

## What does not work

- larql-router as `infer.grid_url`.  It serves none of `describe`, `walk`,
  `relations`, or `stats` for a model.
- One model split over servers by layer.  Every server needs the whole vindex,
  because each query runs on a single server.
