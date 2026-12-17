#!/bin/bash
# Starts Claude Code in this folder with the OmniMic plugin, for this session only. Nothing is installed.
cd "$(dirname "$0")"
exec claude --plugin-dir ../plugin "$@"
