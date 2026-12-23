#!/bin/sh
set -eu
mkdir -p "$6"
native_name=$(basename "$1")
cp "$1" "$6/$native_name"
ln -s "$native_name" "$6/libbaux_program.dylib"
portable_name=$(basename "$2")
cp "$2" "$6/$portable_name"
ln -s "$portable_name" "$6/libbaux_portable.dylib"
cp "$3" "$6/libbaux_iree.dylib"
cp "$4" "$6/portable.h"
cp "$5" "$6/model.h"
destination=$6
shift 6
for dependency in "$@"; do
    cp "$dependency" "$destination/"
done
