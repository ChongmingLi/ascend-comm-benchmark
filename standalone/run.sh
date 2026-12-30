#!/usr/bin/env bash
set -eu
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 -u "$kit/suite.py" "$@"
