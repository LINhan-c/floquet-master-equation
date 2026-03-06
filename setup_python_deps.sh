#!/usr/bin/env bash
set -euo pipefail

# Resolve repository root relative to this script
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="$ROOT_DIR/requirements.txt"

if [[ ! -f "$REQ_FILE" ]]; then
  echo "[ERROR] requirements.txt not found: $REQ_FILE" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

# Optional local wheelhouse for air-gapped environments.
# Usage:
#   WHEELHOUSE_DIR=/path/to/wheels ./setup_python_deps.sh
WHEELHOUSE_DIR="${WHEELHOUSE_DIR:-$ROOT_DIR/wheels}"

echo "[INFO] Using python: $PYTHON_BIN"
$PYTHON_BIN --version

set +e
$PYTHON_BIN -c "import numpy, scipy, matplotlib; print('[INFO] deps already installed:', numpy.__version__, scipy.__version__, matplotlib.__version__)"
HAS_DEPS=$?
set -e

if [[ $HAS_DEPS -eq 0 ]]; then
  echo "[INFO] Scientific dependencies are already available."
  exit 0
fi

if [[ -d "$WHEELHOUSE_DIR" ]]; then
  echo "[INFO] Installing from local wheelhouse: $WHEELHOUSE_DIR"
  $PYTHON_BIN -m pip install --user --no-index --find-links "$WHEELHOUSE_DIR" -r "$REQ_FILE"
else
  echo "[INFO] Local wheelhouse not found. Trying online installation via pip."
  $PYTHON_BIN -m pip install --user -r "$REQ_FILE"
fi

$PYTHON_BIN -c "import numpy, scipy, matplotlib; print('[OK] installed:', numpy.__version__, scipy.__version__, matplotlib.__version__)"
