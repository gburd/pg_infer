# Settings

"User" settings can be changed by anyone with `SET`.  "Superuser" settings need
a superuser.

| Setting | Default | Who | Meaning |
|---|---|---|---|
| `infer.default_model` | unset | user | model used when a call names none |
| `infer.data_directory` | `infer` | superuser | where local vindexes live, relative to the data directory |
| `infer.auto_download` | `on` | superuser | allow `hf://` sources |
| `infer.max_memory` | 8192 | config file | MB of mapped models a session keeps before dropping the least recently used |
| `infer.gate_threshold` | 0 | user | lowest `gate_score` that `describe()` and `implies()` keep; 0 keeps scores above a tenth of the best |
| `infer.describe_top_k` | 20 | user | features examined per layer |
| `infer.walk_embed_mode` | `last` | user | `walk()` uses the `last` token, or the `average` of all |
| `infer.similarity_max_layers` | 0 | user | compare only this many evenly spaced layers; 0 is all |
| `infer.parallel_similarity` | `off` | user | scan layers on all cores in `similar_to()` |
| `infer.default_server_url` | unset | superuser | server for remote models registered without one |
| `infer.server_api_key_file` | unset | superuser | file holding the larql-server API key |
| `infer.remote_timeout_ms` | 30000 | user | limit for one request |
| `infer.grid_url` | unset | superuser | where grid models find their servers |
| `infer.grid_poll_interval` | 30 | superuser | seconds between looking again |
| `infer.log_level` | `info` | superuser | `error`, `warn`, `info`, `debug`, or `trace`; read when the library loads |

## Choosing a threshold

Gate scores have no common scale: Qwen 0.5B peaks near 0.1, BitNet b1.58 above
300.  The adaptive default suits both.  Look at a model's scores before fixing
a threshold for it:

```sql
SELECT max(gate_score) FROM walk('France', top => 1);
SELECT * FROM describe('France', threshold => 0.05);
```
