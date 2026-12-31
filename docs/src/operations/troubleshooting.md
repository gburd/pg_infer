# Troubleshooting

## Registration

`permission denied for function infer_create_model`
: Only the extension owner may register models.  See
  [Permissions](../deployment/overview.md#permissions).

`path not permitted`
: A local vindex has to be under `infer.data_directory`.

`gate_vectors.bin is N bytes but layer L ends at M`, or `down_meta.bin is truncated`
: The copy is incomplete.  Copy the vindex again.

`has no gate vectors or no feature metadata`
: The vindex is a slice without the files pg_infer needs, or an old one with
  only `down_meta.jsonl`.  Extract it again.

`vindex format version 3 is not supported`
: pg_infer reads VINDEX2 only.

## Remote servers

`server returned HTTP 401`
: The server wants an API key.  Set `infer.server_api_key_file`.

`the server has several models, so name one as server_model`
: Pass `server_model`, using an id from the message.

`connection refused`
: Check that the server is up with `curl URL/v1/health`, and for a Unix socket
  that the `postgres` user may write to it.

## Queries

`permission denied for schema infer`
: Grant the role access to the registry.  See
  [Permissions](../deployment/overview.md#permissions).

`describe()` returns nothing or noise
: Look at the raw scores with `walk()`.  Small and code-focused models connect
  little; that is the model, not a setting.

`infer() needs a remote or grid model`
: Forward passes run on larql-server, from a vindex extracted with weights.

`ORDER BY col <~> 'query'` is slow
: It scores every row.  Filter first, use `similar_to_many()`, or store the
  scores.  See [Going faster](../performance/optimization.md).

## Loading the library

`could not load library ... libopenblas.so.0`
: Install OpenBLAS: `libopenblas0` on Debian and Ubuntu, `openblas-serial` on Fedora.

`undefined symbol: DatumGetHeapTupleHeader`
: The binary was built for a newer minor release of PostgreSQL.  Upgrade the
  server, or build from source.

`version GLIBC_... not found`
: The release binaries need glibc 2.36 or later.  Build from source.
