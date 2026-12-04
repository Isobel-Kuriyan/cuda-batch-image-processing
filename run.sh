#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p output

make build

./image_processing.exe \
    -n "${1:-500}" \
    -w "${2:-256}" \
    -h "${3:-256}" \
    -t "${4:-256}" \
    2>&1 | tee output/execution_log.txt
