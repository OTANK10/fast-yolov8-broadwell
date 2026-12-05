#!/usr/bin/env bash
# Economies of scale: N images on T cores (default 20), N = 1..200. About 3-4 minutes on ece028.
#
#   source /scratch/$USER/645/venv/bin/activate
#   bash scripts/batch_sweep.sh        # -> results/final/batch.csv; then: python scripts/plot_batch.py
#
# Each N is a fresh process, so the one-time costs (weights load + pack, every thread's first forward,
# which allocates and first-touches its buffers) are measured cold every time and can be amortized over N.
# Two ways to use the T cores for N images:
#   image-parallel  each core takes whole images from a shared queue (no communication between cores)
#   layer-parallel  images one after another, every layer split over the T cores (the strong-scaling scheme)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
T=${T:-20}; REPS=${REPS:-3}
NS=${NS:-"1 2 5 10 19 20 21 30 40 60 80 100 120 140 160 180 200"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=/tmp/yolo_batch_out_${USER:-me}.bin
export OMP_PLACES=cores OMP_PROC_BIND=close

cmake --build build -j >/dev/null
cat "$W" > /dev/null   # weights into the OS file cache, so load_ms is reading + packing, not the disk
echo "mode,images,threads,image_parallel_ms,layer_parallel_ms,load_ms,first_fwd_ms,warm_other_ms" > "$OUT/batch.csv"
for N in $NS; do
  ./build/yolov8n $W $I $O $REPS --threads $T --batch $N | tee "$OUT/batch_n$N.txt" | grep '^csv,batch' | cut -d, -f2- >> "$OUT/batch.csv"
  printf "  N=%-4s %s\n" "$N" "$(grep -E '^image-parallel' "$OUT/batch_n$N.txt")"
done
echo "wrote $OUT/batch.csv; plot: python scripts/plot_batch.py"
