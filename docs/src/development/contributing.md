# Contributing

## Setup

You need Rust 1.96 or later, clang, OpenBLAS, and PostgreSQL 18 or 19 with
its development headers.

```sh
cargo install cargo-pgrx --version 0.19.4 --locked
cargo pgrx init --pg18 $(which pg_config)
```

`nix develop` (PostgreSQL 18) and `nix develop .#pg19` provide all of it.

`cargo pgrx init --pg19 download` fetches 19rc2.  To test the release, build or
install 19.0 and pass its `pg_config`.

## Checks

```sh
cargo fmt --all -- --check
cargo clippy --workspace --exclude pg_infer -- -D warnings
cargo clippy -p pg_infer -- -D warnings
cargo test --workspace --exclude pg_infer
cargo pgrx test pg18
ci/schema.sh --check
```

The extension tests in `src/lib.rs` write a two-layer model by hand and query it
through SQL.  Extend them for anything that changes a result.

`crates/infer-client/tests/openapi_contract.rs` checks our types against
larql-server's own OpenAPI document.  `scripts/live_server_test.sh` runs against
a real server.

## Changing SQL objects

`sql/pg_infer--<version>.sql` is generated.  Run `ci/schema.sh` after changing a
function or an `extension_sql!` block.

## Releasing

1. Set the version in `Cargo.toml`, `META.json`, `pg_infer.control`, and
   `docs/src/deployment/docker.md`, and rename the file in `sql/`.
2. Add a section to [Versioning](../compatibility/versioning.md).
3. Tag `v<version>` and push the tag to GitHub, which builds the binaries,
   tests them on Debian and Ubuntu, and publishes to PGXN.

`ci/build-release.sh` and `ci/test-release.sh` run the same steps in a
container on your machine.
