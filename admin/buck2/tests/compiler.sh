#!/bin/sh
set -eu
if [ -n "${BAUX_TEST_SITE:-}" ]; then
    case "$BAUX_TEST_SITE" in
        /*) site_dir="$BAUX_TEST_SITE" ;;
        *) site_dir="$PWD/$BAUX_TEST_SITE" ;;
    esac
else
    site_dir=$(mktemp -d "${TMPDIR:-/tmp}/baux-compiler.XXXXXX")
    test_status=0
    trap 'test_status=$?; rm -rf "$site_dir"; exit "$test_status"' EXIT HUP INT TERM
    "$BAUX_TEST_PYTHON" -m zipfile -e "$BAUX_TEST_WHEEL" "$site_dir"
    if [ -f "$site_dir/baux/.dylibs/hlo_import" ]; then
        chmod +x "$site_dir/baux/.dylibs/hlo_import"
    fi
fi
export PYTHONPATH="$site_dir"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
case "${BAUX_TEST_SUITE:-compiler}" in
    compiler)
        set -- \
            tests/compiler/testcomparison.py \
            tests/compiler/testdocs.py \
            tests/compiler/testprogram.py \
            tests/compiler/testreduce.py \
            tests/compiler/testtensor.py \
            "$@"
        ;;
    compiler-fbt) set -- tests/compiler/testfbt.py "$@" ;;
    compiler-model) set -- tests/compiler/testmodel.py "$@" ;;
    fbt) set -- tests/compiler/researchfbt.py "$@" ;;
    *) echo "Unknown compiler validation suite: $BAUX_TEST_SUITE" >&2; exit 2 ;;
esac
"$BAUX_TEST_PYTHON" -m pytest -q -p no:cacheprovider -c /dev/null \
    --confcutdir=tests/compiler "$@"
