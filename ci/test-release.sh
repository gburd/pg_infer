#!/usr/bin/env bash
# ci/test-release.sh PG_MAJOR TARBALL
#
# Install a release tarball the way INSTALL.md says, as root in a clean Debian
# or Ubuntu container, and use it.  Catches a library that does not load.
set -euo pipefail

PG="${1:?usage: test-release.sh PG_MAJOR TARBALL}"
TARBALL="${2:?usage: test-release.sh PG_MAJOR TARBALL}"
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl libopenblas0 \
  postgresql-common >/dev/null
/usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y >/dev/null
apt-get install -y -qq --no-install-recommends "postgresql-$PG" >/dev/null

tar xzf "$TARBALL" -C /tmp
cd "/tmp/$(basename "$TARBALL" .tar.gz)"
bin="/usr/lib/postgresql/$PG/bin"
install -m 755 lib/pg_infer.so "/usr/lib/postgresql/$PG/lib/"
install -m 644 share/extension/* "/usr/share/postgresql/$PG/extension/"

data="$(mktemp -d)"
chown postgres "$data"
run() { runuser -u postgres -- "$@"; }
run "$bin/initdb" -D "$data" >/dev/null
run "$bin/pg_ctl" -D "$data" -o "-c listen_addresses='' -k /tmp" -l /tmp/pg.log -w start >/dev/null
run "$bin/psql" -X -w -v ON_ERROR_STOP=1 -h /tmp -d postgres -At \
  -c "CREATE EXTENSION pg_infer" \
  -c "SELECT version(), extversion FROM pg_extension WHERE extname = 'pg_infer'" \
  -c "SELECT count(*) FROM infer_models()"
run "$bin/pg_ctl" -D "$data" -m fast stop >/dev/null
