#!/usr/bin/env bash
# Everything the final report needs, in one run on ece028 (about 15-25 minutes).
#
#   source /scratch/$USER/645/venv/bin/activate
#   bash scripts/final_sweep.sh            # -> results/final/*.csv, *.txt; then: python scripts/plot_final.py
#
#  1. build, unit tests (every kernel incl. conv_2x6 vs the reference)
#  2. end-to-end correctness: conv_2x6 pipeline vs OpenCV DNN (raw tensor + detections)
#  3. 1 core: mid-project team kernels vs conv_2x6, whole network; OpenCV DNN 1 thread
#  4. strong scaling, whole network: 1 image, T = 1..20 threads (ours and OpenCV)
#  5. weak scaling, whole network: P images on P threads, one image each
#  6. per-layer, kernel only: conv_2x6 on every 3x3 s1 / 3x3 s2 / 1x1 layer, T = 1..20 (vs real outputs)
#  7. OpenMP costs: fork/join, barrier, reduce (linear / MST / bucket)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final; mkdir -p "$OUT"
REPS=${REPS:-20}
CORE=${CORE:-2}   # the core for the 1-thread runs (as in pipeline/README.md)
TS=${TS:-"1 2 4 6 8 10 12 16 20"}
W=data/models/yolov8n_weights.bin; I=data/pipeline/input.bin; O=data/pipeline/output.bin
export OMP_PLACES=cores OMP_PROC_BIND=close   # one thread per physical core

echo "== 1. build + tests"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DYOLO_ENABLE_BROADWELL=ON >/dev/null
cmake --build build -j >/dev/null
ctest --test-dir build --output-on-failure | tail -2
bash scripts/machine_info.sh > "$OUT/machine.txt" 2>&1 || true

echo "== 2. correctness vs OpenCV (conv_2x6 everywhere)"
python pipeline/compare_opencv.py 2>&1 | grep -v WARN | tee "$OUT/correctness.txt"

echo "== 3. one core: team kernels vs conv_2x6, and OpenCV"
taskset -c $CORE ./build/yolov8n $W $I $O $REPS --kernels team | tee "$OUT/pipeline_t1_team.txt" | grep -E "^total:"
taskset -c $CORE ./build/yolov8n $W $I $O $REPS --kernels 2x6  | tee "$OUT/pipeline_t1_2x6.txt"  | grep -E "^total:"

echo "== 4. strong scaling (1 image)"
echo "mode,kernels,threads,total_ms,s1_ms,s2_ms,c1x1_ms,sppf_ms,softmax_ms,glue_ms,flops_per_cycle_all_threads" > "$OUT/strong.csv"
echo "threads,forward_median_ms" > "$OUT/opencv_strong.csv"
for T in $TS; do
  ./build/yolov8n $W $I $O $REPS --threads $T > "$OUT/pipeline_t$T.txt"
  grep '^csv,strong' "$OUT/pipeline_t$T.txt" | cut -d, -f2- >> "$OUT/strong.csv"
  ms=$(python baseline/infer.py --model data/models/yolov8n.onnx --source baseline/bus640.png --bench $REPS \
        --no-show --threads $T 2>/dev/null | sed -n 's/.*median \([0-9.]*\)).*/\1/p')
  echo "$T,$ms" >> "$OUT/opencv_strong.csv"
  echo "  T=$T  ours $(tail -1 "$OUT/strong.csv" | cut -d, -f4) ms   OpenCV $ms ms"
done

echo "== 5. weak scaling (P images on P threads)"
echo "mode,kernels,images,round_ms,ms_per_image" > "$OUT/weak.csv"
for P in $TS; do
  ./build/yolov8n $W $I $O $REPS --images $P | grep '^csv,weak' | cut -d, -f2- >> "$OUT/weak.csv"
  echo "  P=$P  $(tail -1 "$OUT/weak.csv")"
done

echo "== 6. per layer, kernel only (conv_2x6), every kind and thread count"
[ -f data/tensors/b1/layers.csv ] || { echo "  no data/tensors/b1: run python scripts/dump_layers.py --batch 1 first"; exit 1; }
for kind in 3x3s1 3x3s2 1x1; do
  for T in $TS; do
    REPS=$REPS scripts/run_kernels.sh c2x6 $kind 1 $T > /dev/null
    mv results/c2x6_b1_t$T.csv "$OUT/layers_${kind}_t$T.csv"
  done
  echo "  $kind done"
done
REPS=$REPS scripts/run_kernels.sh s1_v2 3x3s1 1 1 > /dev/null && mv results/s1_v2_b1_t1.csv "$OUT/layers_3x3s1_v2_t1.csv"
REPS=$REPS scripts/run_kernels.sh s1_v10 3x3s1 1 1 > /dev/null && mv results/s1_v10_b1_t1.csv "$OUT/layers_3x3s1_v10_t1.csv"

echo "== 7. OpenMP costs"
./build/bench_omp --csv "$OUT/omp_costs.csv" > "$OUT/omp_costs.txt"

echo "done -> $OUT ; now: python scripts/plot_final.py"
