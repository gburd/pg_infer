# Benchmarks

Measured on 2026-12-30 on one EC2 c7i.8xlarge (32 vCPU), Fedora 43, PostgreSQL
18.7 built with assertions, with a local Qwen 0.5B vindex (480 MB, 24 layers of
4864 features, f16).

| | 0.1.8-alpha | 0.1.9-alpha |
|---|---|---|
| `describe('France')`, warm session | 240 ms | 40 ms |
| private memory of a session after one `describe()` | 850 MB | 85 MB |

The latencies are medians of 30 calls after 5 warm-up calls.  The two builds
alternated over 10 runs.  Runs of the old build had medians from 236 to 241 ms,
and runs of the new one from 39.6 to 39.9 ms.  Both returned the same rows.

Single measurements of 0.1.9-alpha on the same machine:

| | Time |
|---|---|
| first `describe()` of a session, which loads the model | 534 ms |
| `similar_to()` | 75 ms |
| `similar_to()` with `infer.parallel_similarity = on` | 5 ms |
| `similar_to_many()` with 20 texts | 764 ms |
| `describe_many()` with 300 texts, remote, larql-server on the same host | 300 ms |

The host was virtual and its clock was not fixed, so expect other absolute
numbers elsewhere.

For remote models under load, see
[BitNet qualification](../operations/bitnet-qualification.md).  The scripts in
`benches/` run with pgbench:

```sh
psql -d test -f benches/schema.sql
pgbench -n -c 32 -T 60 -f benches/pgbench_similar_to.sql
pgbench -n -c 32 -T 60 -f benches/pgbench_semantic_rerank.sql
```
