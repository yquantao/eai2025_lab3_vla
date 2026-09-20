#!/usr/bin/env bash
# Source this file after activating the Python 3.10 virtual environment.
# Only configure matching CPython headers; do not build/replace the interpreter.
if ! python -c 'import sysconfig; from pathlib import Path; assert (Path(sysconfig.get_path("include")) / "Python.h").is_file()' 2>/dev/null; then
  PYTHON_VERSION="$(python -c 'import platform; print(platform.python_version())')"
  HEADER_ROOT="$VIRTUAL_ENV/build-headers"
  HEADER_SOURCE="$HEADER_ROOT/Python-$PYTHON_VERSION"
  if [ ! -f "$HEADER_SOURCE/pyconfig.h" ]; then
    mkdir -p "$HEADER_ROOT"
    curl -fL "https://www.python.org/ftp/python/$PYTHON_VERSION/Python-$PYTHON_VERSION.tgz" \
      -o "$HEADER_ROOT/Python.tgz"
    tar -xzf "$HEADER_ROOT/Python.tgz" -C "$HEADER_ROOT"
    (cd "$HEADER_SOURCE" && ./configure --without-ensurepip --enable-shared)
  fi
  export CPATH="$HEADER_SOURCE/Include:$HEADER_SOURCE${CPATH:+:$CPATH}"
fi
