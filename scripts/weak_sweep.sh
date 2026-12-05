#!/usr/bin/env bash
# Weak scaling with K images per core (default 10): P cores process K*P images, image-parallel. ~2 min on ece028.
#
#   bash scripts/weak_sweep.sh          # -> results/final/weak_k10.csv; then: python scripts/plot_scaling.py
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
K=${K:-10}; REPS=${REPS:-3}; TS=${TS:-"1 2 4 6 8 10 12 16 20"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=/tmp/yolo_weak_out_${USER:-me}.bin
export OMP_PLACES=cores OMP_PROC_BIND=close
cmake --build build -j >/dev/null
echo "images,threads,image_parallel_ms,layer_parallel_ms,load_ms,first_fwd_ms,warm_other_ms" > "$OUT/weak_k$K.csv"
for P in $TS; do
  N=$((K * P))
  ./build/yolov8n $W $I $O $REPS --threads $P --batch $N | grep '^csv,batch' | cut -d, -f3- >> "$OUT/weak_k$K.csv"
  printf "  P=%-3s N=%-4s %s\n" "$P" "$N" "$(tail -1 "$OUT/weak_k$K.csv")"
done
echo "wrote $OUT/weak_k$K.csv"
