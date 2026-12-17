#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --frozen --extra mcp python demo/check.py
