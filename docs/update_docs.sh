#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

venv=../.cache/docs-venv
if [[ ! -x "$venv/bin/python" ]]; then
    bootstrap_python=${DOCS_PYTHON:-python3.12}
    if ! command -v "$bootstrap_python" >/dev/null; then
        printf 'Python 3.12 is required. Set DOCS_PYTHON to its executable path.\n' >&2
        exit 1
    fi
    "$bootstrap_python" -m venv "$venv"
fi

docs_python="$venv/bin/python"
"$docs_python" -m pip install --quiet ctranslate2 -r requirements.txt
"$docs_python" generate.py python
"$docs_python" -m sphinx -b html . build
