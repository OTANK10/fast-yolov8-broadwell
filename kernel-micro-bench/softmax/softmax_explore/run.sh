#!/usr/bin/env bash
# Build all 39 softmax variants for Broadwell and run them on one core.
# Output: correctness + el/cycle and FLOPs/cycle at A = 8400 (YOLOv8n) and A = 480.
set -e
cd "$(dirname "$0")"
gcc -O3 -march=broadwell -DVARIANTS=ALL_VARIANTS -DNVARIANTS=ALL_N \
    bench.c v_all.c v_w12.c v_w34.c v_w56.c kernel.c -o sm_bench -lm
CORE=${1:-2}
for i in 1 2 3; do
  echo "=== run $i (core $CORE) ==="
  taskset -c "$CORE" ./sm_bench | tee "results_run$i.txt"
done
