#!/usr/bin/env bash
# Strips vs a 2D processor grid for dividing one image (about 5 minutes on ece028).
#
#   bash scripts/grid_sweep.sh          # -> results/final/grid_*.csv; then: python scripts/plot_grid.py
#
#   strips (conv_2x6):       each layer's output split into (16-channel group, full-width row) items
#   grid   (conv_2x6_grid):  each layer's output plane split into PR x PC spatial blocks, all channels
#                            per block (20 cores: 4x5 by default; FASTYOLO_GRID=RxC picks another shape)
# Same microkernels, same glue; only how the 20 cores share each conv layer changes.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
REPS=${REPS:-20}; TS=${TS:-"1 2 4 6 8 10 12 16 20"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=/tmp/yolo_grid_out_${USER:-me}.bin
export OMP_PLACES=cores OMP_PROC_BIND=close

echo "== build + tests (grid kernel at 4, 6 and 20 threads)"
cmake --build build -j >/dev/null
for T in 4 6 20; do OMP_NUM_THREADS=$T ./build/test_kernels 2>/dev/null | tail -1; done

echo "== 1. whole network, 1 image, strips vs grid, T = $TS"
H="mode,kernels,threads,total_ms,s1_ms,s2_ms,c1x1_ms,sppf_ms,softmax_ms,glue_ms,flops_per_cycle_all_threads"
echo "$H" > "$OUT/grid_strong.csv"
for T in $TS; do
  for K in 2x6 grid; do
    ./build/yolov8n $W $I $O $REPS --threads $T --kernels $K | grep '^csv,strong' | cut -d, -f2- >> "$OUT/grid_strong.csv"
  done
  echo "  T=$T  $(grep ",2x6,$T," "$OUT/grid_strong.csv" | cut -d, -f4) ms strips   $(grep ",grid,$T," "$OUT/grid_strong.csv" | cut -d, -f4) ms grid"
done

echo "== 2. 20 cores, every grid shape (rows x columns of cores)"
echo "shape,$H" > "$OUT/grid_shapes.csv"
./build/yolov8n $W $I $O $REPS --threads 20 --kernels 2x6 | grep '^csv,strong' | cut -d, -f2- | sed 's/^/strips,/' >> "$OUT/grid_shapes.csv"
for G in 20x1 10x2 5x4 4x5 2x10 1x20; do
  FASTYOLO_GRID=$G ./build/yolov8n $W $I $O $REPS --threads 20 --kernels grid | grep '^csv,strong' | cut -d, -f2- | sed "s/^/$G,/" >> "$OUT/grid_shapes.csv"
  echo "  $G  $(tail -1 "$OUT/grid_shapes.csv" | cut -d, -f5) ms"
done

echo "== 3. per layer at 20 cores, grid 4x5 (strips: layers_<kind>_t20.csv from final_sweep.sh)"
for kind in 3x3s1 3x3s2 1x1; do
  REPS=$REPS scripts/run_kernels.sh c2x6g $kind 1 20 | grep -E "PASS|FAIL" | tail -1
  mv results/c2x6g_b1_t20.csv "$OUT/layers_${kind}_grid_t20.csv"
done
echo "done: python scripts/plot_grid.py"
