#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

for arg in "$@"; do
    case "$arg" in
        --plan|--check|--collect|--report|--archive|--submit-only|-h|--help)
            exec bash "$here/run_matrix.sh" Hopper "$@" ;;
    esac
done
exec bash "$here/run_matrix.sh" Hopper --submit-only "$@"
