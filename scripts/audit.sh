#!/bin/bash
# Looks for known vulnerabilities in both lock files. Exceptions are explained in osv-scanner.toml.
set -euo pipefail
cd "$(dirname "$0")/.."
list="$(mktemp -d)"
trap 'rm -rf "$list"' EXIT
for project in . envs/sam31; do
  # Packages pinned to a git commit have no release to look up.
  uv export --quiet --locked --project "$project" --no-emit-project --no-hashes --no-annotate --no-header | sed -e '/ @ git/d' -e 's/ ;.*//' > "$list/requirements.txt"
  uvx pip-audit@2.10.1 --strict --no-deps --disable-pip -r "$list/requirements.txt" --ignore-vuln GHSA-rr9w-vmjp-9cg9
done
