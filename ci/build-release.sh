#!/usr/bin/env bash
# ci/build-release.sh PG_MAJOR VERSION
#
# Build the release tarball for one PostgreSQL major, as root in a debian:12
# container.  The library needs at least the glibc and libstdc++ it was built
# with, so the oldest supported distribution builds it.  PostgreSQL comes from
# apt.postgresql.org: `cargo pgrx init --pg19 download` fetches 19rc2.
set -euo pipefail

PG="${1:?usage: build-release.sh PG_MAJOR VERSION}"
VERSION="${2:?usage: build-release.sh PG_MAJOR VERSION}"
export DEBIAN_FRONTEND=noninteractive CARGO_TERM_COLOR=never

apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential ca-certificates clang cmake curl libclang-dev \
  libopenblas-dev libreadline-dev pkg-config postgresql-common zlib1g-dev >/dev/null
/usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y >/dev/null
apt-get install -y -qq --no-install-recommends \
  "postgresql-$PG" "postgresql-server-dev-$PG" >/dev/null

if ! command -v cargo >/dev/null; then
  curl -sSf -o /tmp/rustup-init \
    https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x /tmp/rustup-init
  /tmp/rustup-init -y -q --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

pg_config="/usr/lib/postgresql/$PG/bin/pg_config"
cargo install -q cargo-pgrx --version 0.19.4 --locked
cargo pgrx init "--pg$PG" "$pg_config"
minor="$("$pg_config" --version | awk '{print $2}')"

staging="$PWD/target/staging-pg$PG"
cargo pgrx package --pg-config "$pg_config" --out-dir "$staging" \
  --no-default-features --features "pg$PG"

# `package` mirrors the builder's absolute paths; ship a layout that means
# something on the user's machine.  `install` fails if a file is missing.
name="pg_infer-$VERSION-pg$PG-x86_64-linux"
install -D -m 755 -t "$name/lib" "$staging/usr/lib/postgresql/$PG/lib/pg_infer.so"
install -D -m 644 -t "$name/share/extension" \
  "$staging/usr/share/postgresql/$PG/extension/pg_infer.control" \
  "$staging/usr/share/postgresql/$PG/extension/pg_infer--$VERSION.sql"
cat > "$name/INSTALL.md" <<DOC
# pg_infer $VERSION for PostgreSQL $PG

For x86_64 Linux with glibc 2.36 or later, and PostgreSQL $minor or a later $PG
release.  It may not load on an older minor release: upgrade the server or
build from source.  Tested on Debian 12 and 13 and on Ubuntu 24.04.

1. Install OpenBLAS: \`apt install libopenblas0\` or \`dnf install openblas-serial\`.
2. Copy the files into place:

       sudo install -m 755 lib/pg_infer.so "\$(pg_config --pkglibdir)/"
       sudo install -m 644 share/extension/* "\$(pg_config --sharedir)/extension/"

3. In the database, run \`CREATE EXTENSION pg_infer;\`

To build from source instead:

    cargo install cargo-pgrx --version 0.19.4 --locked
    cargo pgrx init --pg$PG "\$(which pg_config)"
    cargo pgrx install --release
DOC
tar czf "$name.tar.gz" "$name"
tar tzf "$name.tar.gz"
