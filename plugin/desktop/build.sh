#!/bin/bash
# Packs the same server as a desktop extension: dist/omnimic.mcpb. Open it with the Claude desktop app (chat).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(cd .. && pwd)/dist TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
rsync -aL --exclude __pycache__ --exclude .venv --exclude '*.pyc' server python weights.json desktop/manifest.json "$TMP/"
npx --yes @anthropic-ai/mcpb@2.1.2 validate "$TMP/manifest.json"
npx --yes @anthropic-ai/mcpb@2.1.2 pack "$TMP" "$OUT/omnimic.mcpb"
