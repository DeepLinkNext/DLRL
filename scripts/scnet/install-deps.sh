#!/usr/bin/env bash
set -euo pipefail
root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
image=${DLRL_SCNET_IMAGE:-$root/images/vllm-das-0181.sif}
module load apps/apptainer/1.3.4
cd "$root"
test ! -e deps
pip_sources=()
if [[ -d $root/train-wheelhouse ]]; then pip_sources+=(--find-links "$root/train-wheelhouse"); fi
stage=$(mktemp -d "$root/deps.build.XXXXXX")
grep -vE '^(#|git\+|ipython[[:space:]]*$|mlflow[[:space:]]*$|[[:space:]]*$)' src/verl-das/requirements.txt > deps-requirements.txt
printf '%s\n' 'accelerate' 'pyarrow>=19' 'tensordict>=0.8,<=0.10,!=0.9.0' 'TransferQueue==0.1.8' 'math_verify' 'latex2sympy2_extended' >> deps-requirements.txt
apptainer exec --cleanenv --bind "$root" "$image" bash -s -- "$root" "$stage" "${pip_sources[@]}" <<'INNER'
set -euo pipefail
root=$1
stage=$2
shift 2
python -m pip list --format=freeze |
    grep -Ei '^(torch|torchvision|torchaudio|vllm[^=]*|triton[^=]*|pytorch-triton[^=]*)==' > "$stage/das-constraints.txt"
python -m pip install --dry-run --report "$stage/plan.json" \
    --disable-pip-version-check --no-build-isolation --progress-bar off "$@" \
    --constraint "$stage/das-constraints.txt" --requirement "$root/deps-requirements.txt"
python - "$stage" <<'PYTHON'
import json
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
plan = json.loads((stage / "plan.json").read_text())["install"]
urls = [entry["download_info"]["url"] for entry in plan]
target = stage / "site-packages"
target.mkdir()
if urls:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
                    "--no-build-isolation", "--target", str(target), *urls], check=True)
PYTHON
INNER
site=$(find "$stage" -type d -name site-packages -print -quit)
test -n "$site"
for path in "$site/torch" "$site/vllm" "$site/triton"; do
    # A target install may resolve a vendor binary dependency even though it is
    # already in the image. Refuse to shadow the image's compiled stack.
    if [[ -e $path ]]; then
        printf 'Unexpected image binary in overlay: %s\n' "$path" >&2
        exit 1
    fi
done
mv -T "$site" deps
