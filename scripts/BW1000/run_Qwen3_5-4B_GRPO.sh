#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${DLRL_PYTHON:-python3}" "$here/../launch.py" "${here##*/}" "${0##*/}" "$@"
