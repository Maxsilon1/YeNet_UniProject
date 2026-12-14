#!/usr/bin/env bash
# Linux / WSL2. Uses shared resilient queue, preserving Linux generator and OUT.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# == 0 )); then set -- run; fi
exec "${PYTHON:-python}" -u ./run_night_windows.py --linux "$@"
