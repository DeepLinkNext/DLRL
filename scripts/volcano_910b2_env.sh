# Sourced in the A2 training container. Use the offline wheel sets on its PVC.
python -m venv --system-site-packages /tmp/dlrl-venv
export PATH="/tmp/dlrl-venv/bin:$PATH"
python -m pip install --no-index --no-deps "$DLRL_ASCEND_WHEEL_ROOT"/wheels/*.whl
python -m pip install --no-index --no-deps --target /tmp/dlrl-eval-overlay \
    "$DLRL_ASCEND_WHEEL_ROOT"/eval-wheels/*.whl
export DLRL_PYTHON=/tmp/dlrl-venv/bin/python
export PYTHONPATH="/tmp/dlrl-eval-overlay${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
