#!/bin/sh
set -eu
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PINS_JSON="$SCRIPT_DIR/../admin/pins.json"
VERSION=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sleef"]["version"])' "$PINS_JSON")
SHA256=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sleef"]["sha256"])' "$PINS_JSON")
target="$1"
install="$target/install"
if [ -f "$install/lib/libsleef.a" ]; then
    exit 0
fi
mkdir -p "$target"
archive="$target/source.tar.gz"
if [ ! -f "$archive" ]; then
    curl -sSL -o "$archive" "https://codeload.github.com/shibatch/sleef/tar.gz/refs/tags/$VERSION"
fi
actual=$(shasum -a 256 "$archive" | awk '{print $1}')
if [ "$actual" != "$SHA256" ]; then
    echo "SLEEF checksum mismatch: got $actual, expected $SHA256" >&2
    exit 1
fi
tar -xzf "$archive" -C "$target"
cmake -S "$target/sleef-$VERSION" -B "$target/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install" \
    -DBUILD_SHARED_LIBS=OFF \
    -DSLEEF_BUILD_TESTS=OFF \
    -DSLEEF_BUILD_DFT=OFF \
    -DSLEEF_BUILD_QUAD=OFF \
    -DSLEEF_ENABLE_TLFLOAT=OFF
cmake --build "$target/build" --parallel 4
cmake --install "$target/build"
