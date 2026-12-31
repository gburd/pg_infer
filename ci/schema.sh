#!/usr/bin/env bash
# ci/schema.sh [--check]
#
# Regenerate sql/pg_infer--<version>.sql from the source, or with --check fail
# if it is out of date.
set -euo pipefail
cd "$(dirname "$0")/.."

version="$(sed -n "s/^default_version *= *'\(.*\)'/\1/p" pg_infer.control)"
file="sql/pg_infer--$version.sql"
new="$(mktemp)"
trap 'rm -f "$new"' EXIT

# Source line numbers would make every edit look like a schema change.
cargo pgrx schema pg18 | sed -E 's|^(-- src/[^:]+):[0-9]+$|\1|' > "$new"
[ -s "$new" ]

if [ "${1:-}" = --check ]; then
  # pgrx does not promise an order, so compare the lines rather than the text.
  diff <(sort "$file") <(sort "$new") ||
    { echo "$file is out of date; run ci/schema.sh" >&2; exit 1; }
else
  cat "$new" > "$file"
fi
