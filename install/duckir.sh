#!/usr/bin/env bash
# Builds the DuckIR extension the benchmark ran: cwida/DuckIR at commit 58b2985 (v0.3.0 plus three commits),
# compiled natively (PDX_PORTABLE off: -march=native, AVX-512 on the Zen 4 benchmark machine) against DuckDB
# v2.0.1, into opt/duckir/duckir.duckdb_extension. The Python client must be duckdb 2.0.1 (pyproject.toml).
#
# Needs git, cmake, ninja and a C++17 compiler; vcpkg is cloned into opt/src/vcpkg unless VCPKG_TOOLCHAIN_PATH is
# set. The build compiles DuckDB itself: 30-60 minutes on 12 cores.
#
# The alternative is the community extension (DUCKIR_EXTENSION=community when running the DuckIR scripts): one
# INSTALL away, but a different binary (portable AVX2 build, v0.3.0 exactly) from the one the numbers come from.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
COMMIT=${DUCKIR_COMMIT:-58b2985}
DUCKDB_VERSION=v2.0.1
VCPKG_COMMIT=cd61e1e26a038e82d6550a3ebbe0fbbfe7da78e3   # the vcpkg commit DuckDB's community extensions build with
SRC="$ROOT/opt/src/DuckIR"
mkdir -p "$ROOT/opt/src" "$ROOT/opt/duckir"

if [ -z "${VCPKG_TOOLCHAIN_PATH:-}" ]; then
    [ -d "$ROOT/opt/src/vcpkg" ] || git clone -q https://github.com/microsoft/vcpkg.git "$ROOT/opt/src/vcpkg"
    git -C "$ROOT/opt/src/vcpkg" checkout -q $VCPKG_COMMIT
    [ -x "$ROOT/opt/src/vcpkg/vcpkg" ] || "$ROOT/opt/src/vcpkg/bootstrap-vcpkg.sh" -disableMetrics
    export VCPKG_TOOLCHAIN_PATH="$ROOT/opt/src/vcpkg/scripts/buildsystems/vcpkg.cmake"
fi

[ -d "$SRC" ] || git clone -q https://github.com/cwida/DuckIR.git "$SRC"
cd "$SRC"
git fetch -q origin
git checkout -q $COMMIT
git log --oneline -1
git submodule update --init --recursive
# PDX_PORTABLE is set over two lines ("set(PDX_PORTABLE" / "    ON ..."): off, so PDX and SuperKMeans compile for
# the build machine's CPU instead of the distributed binary's portable AVX2 flags
sed -i '/^set(PDX_PORTABLE$/{n;s/ON/OFF/}' CMakeLists.txt
grep -A1 '^set(PDX_PORTABLE$' CMakeLists.txt
GEN=ninja DUCKDB_VERSION=$DUCKDB_VERSION make release
cp build/release/extension/duckir/duckir.duckdb_extension "$ROOT/opt/duckir/"
echo "DuckIR built: $(ls -la "$ROOT/opt/duckir/duckir.duckdb_extension")"
