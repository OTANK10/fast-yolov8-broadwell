#!/usr/bin/env bash
# Ours vs OpenCV DNN on N = 2..32 images with 20 cores (about 10 minutes on ece028, the first run
# also exports one OpenCV model per batch size into data/models/batch/, which is not committed).
#
#   bash scripts/vs_opencv_sweep.sh     # -> results/final/vs_opencv_{ours,opencv}.csv; python scripts/plot_vs_opencv.py
#
# Ours, per N: whole images per core (shared queue) and each image divided over all cores (--batch N).
# OpenCV, per N: one batched forward on an N-image blob, and N single-image forwards; both on 20 threads.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
T=${T:-20}; REPS=${REPS:-5}; NS=${NS:-"2 4 6 8 10 12 16 20 24 28 32"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=/tmp/yolo_vs_out_${USER:-me}.bin
export OMP_PLACES=cores OMP_PROC_BIND=close
cmake --build build -j >/dev/null

echo "== ours, $T cores"
echo "images,threads,image_parallel_ms,layer_parallel_ms,load_ms,first_fwd_ms,warm_other_ms" > "$OUT/vs_opencv_ours.csv"
for N in $NS; do
  ./build/yolov8n $W $I $O $REPS --threads $T --batch $N | grep '^csv,batch' | cut -d, -f3- >> "$OUT/vs_opencv_ours.csv"
  echo "  N=$N  $(tail -1 "$OUT/vs_opencv_ours.csv")"
done

echo "== OpenCV DNN, $T threads (exports batch models on first use)"
python scripts/opencv_batch.py --ns $NS --threads $T --reps $REPS | tee "$OUT/vs_opencv_opencv.csv"
echo "done: python scripts/plot_vs_opencv.py"
