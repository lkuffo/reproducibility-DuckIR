#!/usr/bin/env bash
# Builds PostgreSQL 18.7 from source into opt/postgres, with pgvector v0.8.7 and pg_vectorsearch v0.2.0, the
# versions the benchmark ran. Both extensions compile for the build machine's CPU (pgvector's default OPTFLAGS
# -march=native; pg_vectorsearch's -Dnative=true, with BLAS).
#
# Needs a C compiler, make, flex, bison, zlib (zlib1g-dev), pkg-config and OpenBLAS (libopenblas-dev); meson and
# ninja come from the Python environment (uv sync), or set MESON=meson to use your own. About 10 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PREFIX="$ROOT/opt/postgres"
SRC="$ROOT/opt/src"
PG_VERSION=18.7
PGVECTOR_VERSION=v0.8.7
PGVS_VERSION=v0.2.0
# meson: your own (MESON=meson), the Python environment's, or through uv
if [ -n "${MESON:-}" ]; then read -ra MESON_CMD <<< "$MESON"
elif [ -x "$ROOT/.venv/bin/meson" ]; then MESON_CMD=("$ROOT/.venv/bin/meson")
elif command -v uv > /dev/null; then MESON_CMD=(uv run --project "$ROOT" meson)
else MESON_CMD=(meson); fi
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
mkdir -p "$SRC"

if [ ! -x "$PREFIX/bin/postgres" ]; then
    cd "$SRC"
    [ -d postgresql-$PG_VERSION ] ||
        curl -sSfL https://ftp.postgresql.org/pub/source/v$PG_VERSION/postgresql-$PG_VERSION.tar.bz2 | tar xj
    cd postgresql-$PG_VERSION
    ./configure -q --prefix="$PREFIX" --without-readline --without-icu
    make -s -j$JOBS && make -s install
fi
PGC="$PREFIX/bin/pg_config"
"$PREFIX/bin/postgres" --version

cd "$SRC"
[ -d pgvector ] || git -c advice.detachedHead=false clone -q --depth 1 --branch $PGVECTOR_VERSION https://github.com/pgvector/pgvector.git
cd pgvector
make -s PG_CONFIG="$PGC" && make -s install PG_CONFIG="$PGC"

cd "$SRC"
[ -d pg_vectorsearch ] || git -c advice.detachedHead=false clone -q --depth 1 --branch $PGVS_VERSION https://github.com/timescale/pg_vectorsearch.git
cd pg_vectorsearch
rm -rf builddir
"${MESON_CMD[@]}" setup builddir --buildtype=release -Dpg_config="$PGC" -Dnative=true -Dblas=enabled
"${MESON_CMD[@]}" install -C builddir

echo "installed in $("$PGC" --pkglibdir):"
ls "$("$PGC" --pkglibdir)" | grep -E 'vector'
