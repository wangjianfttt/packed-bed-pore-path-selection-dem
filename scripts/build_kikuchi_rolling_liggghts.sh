#!/usr/bin/env bash
# Build an isolated LIGGGHTS binary containing rolling_friction kikuchi.
set -euo pipefail

SOURCE_ROOT=${SOURCE_ROOT:-/home/wangjian/LIGGGHTS-INL-inl}
BUILD_ROOT=${BUILD_ROOT:-/data1/wangjian/fractional_dem_project/build/liggghts_kikuchi}
EXTENSION_HEADER=${EXTENSION_HEADER:?Set EXTENSION_HEADER to rolling_model_kikuchi.h}
TARGET=${TARGET:-mpi_ubuntu-22.04}

if [[ -e "$BUILD_ROOT" ]]; then
  echo "Refusing to overwrite existing build directory: $BUILD_ROOT" >&2
  exit 2
fi
mkdir -p "$(dirname "$BUILD_ROOT")"
cp -a "$SOURCE_ROOT" "$BUILD_ROOT"
install -m 0644 "$EXTENSION_HEADER" "$BUILD_ROOT/src/rolling_model_kikuchi.h"
make -C "$BUILD_ROOT/src" "$TARGET" -j1
cp "$BUILD_ROOT/src/lmp_$TARGET" "$BUILD_ROOT/src/lmp_${TARGET}_kikuchi"
sha256sum \
  "$BUILD_ROOT/src/rolling_model_kikuchi.h" \
  "$BUILD_ROOT/src/lmp_${TARGET}_kikuchi" \
  > "$BUILD_ROOT/kikuchi_build_sha256.txt"
