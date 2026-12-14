#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for arg in "$@"; do
    case "$arg" in
        --collect|--report|--archive|-h|--help)
            exec bash "$here/submit_hopper_matrix.sh" "$@" ;;
    esac
done
exec bash "$here/submit_hopper_matrix.sh" --small-gpu "$@"
