#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export P0_BACKEND="$1"
shift
source ./p0_env.sh "$P0_BACKEND"
python3 p0_runner.py "$@"
