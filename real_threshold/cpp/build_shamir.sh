#!/bin/sh
# Build the samp_bfv_shamir Python extension into real_threshold/cpp/build.
# Usage: real_threshold/cpp/build_shamir.sh [python] [cmake] [openfhe-install]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PYTHON=${1:-$ROOT/.venv-real/bin/python}
CMAKE=${2:-$(command -v cmake || echo "$ROOT/.venv-build/bin/cmake")}
OPENFHE=${3:-$ROOT/deps/openfhe-install}
PYBIND11_DIR=$("$PYTHON" -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null || \
    "$ROOT/.venv-build/bin/python" -c "import pybind11; print(pybind11.get_cmake_dir())")
OPENFHE_PY_LIB=$("$PYTHON" -c "import openfhe, os; print(os.path.join(os.path.dirname(openfhe.__file__), 'lib'))")
"$CMAKE" -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$OPENFHE" -Dpybind11_DIR="$PYBIND11_DIR" \
    -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$PYTHON" -DPYTHON_EXECUTABLE="$PYTHON" \
    -DSAMP_OPENFHE_PYTHON_LIB="$OPENFHE_PY_LIB" >/dev/null
# -j1 keeps peak compiler memory low.
"$CMAKE" --build "$HERE/build" --target samp_bfv_shamir -j1
