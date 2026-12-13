#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d .cache/wildreceipt ]; then
  export WILD_ROOT="${WILD_ROOT:-$PWD/.cache/wildreceipt}"
fi
if [ -f .cache/cord-v2-validation.arrow ]; then
  export CORD_VALIDATION="${CORD_VALIDATION:-$PWD/.cache/cord-v2-validation.arrow}"
fi
if [ -d .cache/minilm ]; then
  export MINILM_DIR="${MINILM_DIR:-$PWD/.cache/minilm}"
fi
python_bin="${PYTHON_BIN:-../snap-and-track/.venv/bin/python}"
if [ -z "${PYTHON_BIN:-}" ] && [ -x .venv/bin/python ]; then
  python_bin=.venv/bin/python
fi
if [ ! -x "$python_bin" ]; then
  python_bin=python3
fi
exec "$python_bin" -B -u run.py "$@"
