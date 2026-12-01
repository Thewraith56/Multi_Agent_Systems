#!/usr/bin/env bash
# Builds a Python 3.11 environment with the pinned JAX version GCBF+ needs and installs the
# authors' GCBF+ code (MIT-REALM/gcbfplus) at the commit this project was tested against.
# For a GPU, replace "jax==0.4.30 / jaxlib==0.4.30" in requirements.txt with "jax[cuda12]==0.4.30".
set -e
cd "$(dirname "$0")"
[ -d gcbfplus ] || git clone https://github.com/MIT-REALM/gcbfplus
git -C gcbfplus checkout -q fb449907bdbf981aa10f0edfecca02663ddc8037
command -v uv >/dev/null || pip install uv
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e gcbfplus --no-deps
.venv/bin/python -c "import jax, gcbfplus; print('jax', jax.__version__, jax.devices())"
