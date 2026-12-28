#!/usr/bin/env bash
set -euo pipefail
root=$1
mkdir -p "$root/record"
for f in "$root"/*.log "$root"/*.json "$root"/*.csv "$root"/*.sha256 "$root"/level/*G1/*.json; do
 if [[ -f "$f" ]]; then cp "$f" "$root/record/"; fi
done
date -Is >"$root/record/exported.txt"
(cd "$root" && tar czf G1-record.tar.gz record && sha256sum G1-record.tar.gz)
