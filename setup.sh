#!/usr/bin/env bash
# Build the Python environment in .venv (about 15 seconds). Run it once in every new session:
#   bash setup.sh && source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

python3.12 -m venv .venv
.venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt

# Import every package once and print its version
.venv/bin/python - <<'PY'
import sys
import jax, matplotlib, nibabel, numpy, numpyro, pydicom, scipy

print("python", sys.version.split()[0])
for module in (numpy, scipy, pydicom, nibabel, matplotlib, jax, numpyro):
    print(module.__name__, module.__version__)
PY
echo "Ready. Now run: source .venv/bin/activate"
