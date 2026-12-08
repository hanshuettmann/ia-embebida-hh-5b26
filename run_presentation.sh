#!/usr/bin/env bash

set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

for python in python3 python; do
    if "$python" -c 'import sys; sys.exit(sys.version_info.major != 3)' 2>/dev/null; then
        exec "$python" run_presentation.py
    fi
done

echo "No se encontró Python 3." >&2
exit 1
