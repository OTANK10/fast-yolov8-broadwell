#!/usr/bin/env bash
# Strong scaling with a fixed workload of N images (default 10) on P = 1..20 cores. ~1 min on ece028.
# Both schemes per P: image-parallel (whole images from a queue, one per core at a time) and
# layer-parallel (images one after another, every layer split over the P cores).
#
#   bash scripts/strong_sweep.sh        # -> results/final/strong_n10.csv; then: python scripts/plot_scaling.py
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
N=${N:-10}; REPS=${REPS:-3}; TS=${TS:-"1 2 4 6 8 10 12 16 20"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=/tmp/yolo_strong_out_${USER:-me}.bin
export OMP_PLACES=cores OMP_PROC_BIND=close
cmake --build build -j >/dev/null
echo "images,threads,image_parallel_ms,layer_parallel_ms,load_ms,first_fwd_ms,warm_other_ms" > "$OUT/strong_n$N.csv"
for P in $TS; do
  ./build/yolov8n $W $I $O $REPS --threads $P --batch $N | grep '^csv,batch' | cut -d, -f3- >> "$OUT/strong_n$N.csv"
  printf "  P=%-3s %s\n" "$P" "$(tail -1 "$OUT/strong_n$N.csv")"
done
echo "wrote $OUT/strong_n$N.csv"
