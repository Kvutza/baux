#!/bin/sh
# Focused verification in the supplied workspace, using its pinned Lake project.
set -eu
if [ "$#" -lt 2 ]; then
    echo "usage: module.sh WORKSPACE BauxResearch.MODULE [...]" >&2
    exit 2
fi
cd "$1/research/lean"
shift

# Validate all targets before invoking Lake. Collect direct imports across the batch.
collect_imports() {
    for module do
        case "$module" in
            BauxResearch|BauxResearch.*) ;;
            *) echo "expected a BauxResearch module: $module" >&2; exit 2 ;;
        esac
        case "$module" in
            *[!A-Za-z0-9_.]*|*..*|*.) echo "invalid module name: $module" >&2; exit 2 ;;
        esac
        source=$(printf '%s' "$module" | tr . /).lean
        if [ ! -f "$source" ]; then
            echo "missing Lean source: $source" >&2
            exit 1
        fi
        # Replace each module with its source path for the single awk invocation.
        shift
        set -- "$@" "$source"
    done
    awk '
        $1 == "import" && $2 ~ /^Mathlib\./ && !seen[$2]++ { print $2 }
        $1 == "public" && $2 == "import" && $3 ~ /^Mathlib\./ && !seen[$3]++ { print $3 }
    ' "$@"
}

# Only bootstrap missing Mathlib imports. Lake checks transitive freshness below.
restore_imports() {
    lib=.lake/packages/mathlib/.lake/build/lib/lean
    while IFS= read -r dependency; do
        path=$(printf '%s' "$dependency" | tr . /)
        if [ ! -f "$lib/$path.olean" ]; then
            set -- "$@" "$dependency"
        fi
    done <<EOF
$imports
EOF
    if [ "$#" -gt 0 ]; then
        lake exe cache get "$@"
    fi
}
imports=$(collect_imports "$@")
if [ -n "$imports" ]; then
    restore_imports
fi

# One dependency graph per batch. Lake replays #print axioms on unchanged modules.
for module do
    shift
    set -- "$@" "+$module:olean"
done
exec lake --log-level=info build "$@"
