#!/bin/bash
# Looks for known vulnerabilities in both lock files. Exceptions are explained in osv-scanner.toml.
set -euo pipefail
cd "$(dirname "$0")/.."
list="$(mktemp -d)"
trap 'rm -rf "$list"' EXIT
for project in . envs/sam31; do
  # Packages pinned to a commit have no release to look up. The test job already checks that the locks are current.
  uv export --quiet --frozen --project "$project" --no-emit-project --no-hashes --no-annotate --no-header | sed -e '/ @ git/d' -e '/ @ https/d' -e 's/ ;.*//' > "$list/requirements.txt"
  status=0
  uvx pip-audit@2.10.1 --strict --no-deps --disable-pip -r "$list/requirements.txt" --format json -o "$list/report.json" || status=$?
  if (( status > 1 )); then exit "$status"; fi
  uv run --no-project --python 3.12 scripts/audit_policy.py "$list/report.json"
  rm "$list/report.json"
done
