#!/bin/bash
# Create the distillation venv at $DISTILL_VENV (default $HOME/venvs/opse_distill) as a --system-site-packages
# overlay on the generator env. Run after setup_gen_env.sh:   bash scripts/setup/setup_distill_env.sh
set -e
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
( eval "$GEN_ACTIVATE" && python -m venv --system-site-packages "$DISTILL_VENV" )
source "$DISTILL_VENV/bin/activate"
pip install -r $OPSE_ROOT/requirements/distill_overlay.txt
PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL python -c "import transformers, verl, math_verify, opse; \
print(transformers.__version__, verl.__version__, verl.__file__)"
