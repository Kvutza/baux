#!/bin/sh
set -eu
# Use the repository's freshly built wheel in the pinned verification environment.
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/baux-submission.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM
"$BAUX_TEST_PYTHON" -m zipfile -e "$BAUX_TEST_WHEEL" "$test_dir"
export PYTHONPATH="$test_dir:$PWD/admin:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
"$BAUX_TEST_PYTHON" -m pytest -q -p no:cacheprovider -c /dev/null \
    --confcutdir=tests/python_api tests/python_api/testsubmission.py
