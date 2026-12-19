#!/bin/sh
set -eu
if [ -n "${BAUX_TEST_SITE:-}" ]; then
    case "$BAUX_TEST_SITE" in
        /*) site_dir="$BAUX_TEST_SITE" ;;
        *) site_dir="$PWD/$BAUX_TEST_SITE" ;;
    esac
else
    site_dir=$(mktemp -d "${TMPDIR:-/tmp}/baux-regional.XXXXXX")
    trap 'rm -rf "$site_dir"' EXIT HUP INT TERM
    "$BAUX_TEST_PYTHON" -m zipfile -e "$BAUX_TEST_WHEEL" "$site_dir"
fi
export PYTHONPATH="$site_dir:$PWD/admin:$PWD:$PWD/tests"
export BAUX_TEST_WHEEL_ROOT="$site_dir"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
exec_python="$BAUX_TEST_PYTHON"

case "${BAUX_PYTEST_SHARD:-all}" in
    api)
        set -- --ignore=tests/python_api/testsubmission.py tests/python_api
        ;;
    api-core)
        set -- \
            --ignore=tests/python_api/testsubmission.py \
            --ignore=tests/python_api/test_fbt.py \
            --ignore=tests/python_api/test_fbtckpt.py \
            --ignore=tests/python_api/test_fbtknobs.py \
            --ignore=tests/python_api/test_expboep.py \
            --ignore=tests/python_api/test_optaxapi.py \
            --ignore=tests/python_api/test_profile.py \
            --ignore=tests/python_api/test_funcmetal.py \
            --ignore=tests/python_api/testmetalopt.py \
            tests/python_api
        ;;
    api-fbt)
        set -- \
            tests/python_api/test_fbt.py \
            tests/python_api/test_fbtckpt.py \
            tests/python_api/test_fbtknobs.py \
            tests/python_api/test_expboep.py \
            tests/python_api/test_optaxapi.py \
            tests/python_api/test_profile.py
        ;;
    api-metal)
        set -- \
            tests/python_api/test_funcmetal.py \
            tests/python_api/testmetalopt.py
        ;;
    parity)
        set -- tests/parity
        ;;
    interop)
        set -- --ignore=tests/interop/test_resident.py tests/interop
        ;;
    resident)
        set -- -k 'not test_torax and not test_tokagym' tests/interop/test_resident.py
        ;;
    tokagym)
        set -- -k 'test_tokagym' tests/interop/test_resident.py
        ;;
    torax)
        set -- -k 'test_torax' tests/interop/test_resident.py
        ;;
    pretrain)
        set -- tests/testpretrain*.py tests/testgemma4tok.py
        ;;
    ops)
        set -- \
            tests/testops*.py \
            tests/testauditwhl.py \
            tests/testbuildbootstrap.py \
            tests/testcmpxvers.py \
            tests/testcuda*.py \
            tests/testrel*.py \
            tests/testbenchdtsel.py \
            tests/testcorpus.py \
            tests/testagentcorpus.py
        ;;
    core)
        set -- \
            --ignore=tests/compiler \
            --ignore=tests/python_api \
            --ignore=tests/parity \
            --ignore=tests/interop \
            --ignore=tests/test_pages.py \
            --ignore=tests/test_repl.py \
            --ignore-glob='tests/testgemma4tok.py' \
            --ignore-glob='tests/testpretrain*.py' \
            --ignore-glob='tests/testops*.py' \
            --ignore=tests/testauditwhl.py \
            --ignore=tests/testbuildbootstrap.py \
            --ignore=tests/testcmpxvers.py \
            --ignore=tests/testcuda.py \
            --ignore=tests/testcudabuck.py \
            --ignore=tests/testrelprov.py \
            --ignore=tests/testrelver.py \
            --ignore=tests/testbenchdtsel.py \
            --ignore=tests/testcorpus.py \
            --ignore=tests/testagentcorpus.py \
            tests
        ;;
    all)
        set -- \
            --ignore=tests/compiler \
            --ignore=tests/test_pages.py \
            --ignore=tests/test_repl.py \
            tests
        ;;
    *)
        echo "Unknown BAUX_PYTEST_SHARD: $BAUX_PYTEST_SHARD" >&2
        exit 2
        ;;
esac

"$exec_python" -m pytest -q -p no:cacheprovider -o pythonpath= \
    -m 'not slow and not gp' \
    "$@"
