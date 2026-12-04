# YOLOv8n end to end on our kernels

## Final version (branch `om/final`)

By default every convolution now runs on **one** microkernel, `conv_2x6` (`src/conv2x6.cpp`): a 2x6 tile (12 accumulators, 2 weight registers, 1 broadcast = 15 of 16 YMM) with the inner step in inline asm (no register copies, no spills), bias as the accumulators' start value and SiLU applied before the store. 3x3 stride 1, 3x3 stride 2 and 1x1 differ only in the pixel stride and the number of taps, so they share it; rows are split exactly into 2x6 and 2x5 tiles. There is no separate bias or SiLU pass and no 1x1 packing/scatter. `--kernels team` still runs the mid-project kernels below for comparison.

```sh
./build/yolov8n W I O 20                    # conv_2x6, 1 thread
./build/yolov8n W I O 20 --kernels team     # mid-project kernels, 1 thread
./build/yolov8n W I O 20 --threads 20       # strong scaling: one image, every layer split over 20 threads
./build/yolov8n W I O 20 --images 20        # weak scaling: 20 images on 20 threads, one image each
bash scripts/final_sweep.sh && python scripts/plot_final.py   # everything for the final report -> results/final/
```

Threads split each layer over (output-channel pair, output row): no thread needs another's partial sums, so the only synchronization is the barrier at the end of each parallel region. `bench_omp` measures that cost (fork/join, barrier) and, for contrast, what reducing partial sums would cost (linear, MST, bucket) if a layer were split over input channels.

## Mid-project pipeline (`--kernels team`)

`build/yolov8n` runs the whole YOLOv8n graph (batch 1, 640x640, FP32, 1 thread) using only the team's kernels, and returns the same `[1, 84, 8400]` tensor as OpenCV DNN's `forward()`. NMS is done by `baseline/infer.py`'s postprocess, for both OpenCV and us.

| Layers | Kernel (unchanged) | How the pipeline calls it |
| --- | --- | --- |
| 32 × 3x3 s1 (C2f bottlenecks, Detect) | `conv3x3_s1_v2`, `src/conv3x3_s1.cpp` (Om, 2x5 tile) | NCHW8c + halo, `pack_weights`, bias + SiLU fused in its epilogue |
| 7 × 3x3 s2 (model.0, 1, 3, 5, 7, 16, 19) | `kernel_v3`, `omalley-kernel-code/kernel.c` (O'Malley, 2x6 tile) | same layout and weights; it computes the conv only, so we add the bias and run `silu()` per output row afterwards |
| 24 × 1x1 (C2f cv1/cv2, SPPF, Detect) | `conv1x1_6x16`, `kernel-micro-bench/conv11/kernel.c` (Simon) | per 6 pixels: pack A (6 x C), C tile starts at the bias, `silu()` on the 6x16 tile, scatter to NCHW8c |
| SiLU after the 1x1 and s2 convs (the 3x3 s1 layers use Om's fused epilogue, `include/epilogue.h`) | `silu`, `kernel-micro-bench/silu/kernel.c` (Simon) | see above (none after the Detect head's final 1x1s) |
| model.9 pools | `sppf_pool_v2`, `src/sppf.cpp` | writes `[x, P(x), P²(x), P³(x)]` straight into the cv2 input |
| DFL softmax | `softmax`, `kernel-micro-bench/softmax/kernel.c` (Simon) | `[4 sides][16 bins][8400]`, exactly the ONNX layout |

Glue (`pipeline/yolov8n.cpp`): weight loading and packing, the 1x1 packing loop, upsample, concat, residual add, input/output layout, DFL expectation, box decode and the class sigmoid. `forward()` follows the ultralytics module names `model.0` … `model.22`.

## Build (ece028)

```sh
cd /scratch/$USER/645/fast-yolov8-broadwell && source /scratch/$USER/645/venv/bin/activate
git fetch origin && git checkout simon/pipeline
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DYOLO_ENABLE_BROADWELL=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Get the model

Any opset-12 export of `yolov8n.pt` works. Use one of these:

```sh
mkdir -p data/models                                                        # a fresh clone has no data/models
cp baseline/yolov8n.onnx data/models/yolov8n.onnx                           # the baseline's file, if you have it
(cd data/models && python ../../baseline/export_onnx.py --out yolov8n.onnx)  # or export (needs torch + ultralytics)
python pipeline/export_weights.py data/models/yolov8n.onnx data/models/yolov8n_weights.bin
```

`compare_opencv.py` writes `yolov8n_weights.bin` itself if it is missing. Model files stay in `data/` and are never committed. Rerunning `scripts/setup.sh` (`scripts/export_model.py`) deletes `data/models/yolov8n.onnx`; copy it again if that happens.

## Correctness vs OpenCV DNN

```sh
python pipeline/compare_opencv.py                     # baseline/bus640.png; --source <img> for another image
```

Expected output (measured here: OpenCV 5.0.0; OpenCV first prints a `[ WARN ...] setPreferableTarget` line, which is harmless):

```
wrote .../data/pipeline/output.bin (1x84x8400), 63 convs
output (1, 84, 8400): max abs err 0.00256 (boxes, px: 0.00256; class scores: 2.58e-06)
max rel err 4.84e-05 over the 33732 elements with |ref| >= 1e-2 (box coords and non-tiny scores)

class          score cv / ours  max box diff px  box (ours)
person         0.8902 / 0.8902  0.0001           [477.3, 225.5, 560.0, 521.3]
person         0.8833 / 0.8833  0.0000           [211.4, 241.4, 283.7, 507.4]
person         0.8784 / 0.8784  0.0000           [110.0, 235.4, 224.8, 536.5]
bus            0.8434 / 0.8434  0.0001           [98.7, 136.7, 554.9, 459.7]
person         0.4363 / 0.4363  0.0000           [80.3, 325.8, 114.2, 514.5]

detections: OpenCV 5, ours 5 -> MATCH
```

The script exits with status 1 if the raw output differs (max rel err > 1e-3 or a class-score error > 1e-4) or the detections differ (different class, a score off by more than 1e-3, or a box off by more than 1 px).

## Performance vs OpenCV DNN (1 core)

Both measurements use the same image and input blob, 1 thread, core 2. The timed regions exclude file I/O, weight packing and pre/postprocessing.

```sh
python pipeline/compare_opencv.py > /dev/null          # writes data/pipeline/input.bin (the OpenCV blob)
taskset -c 2 ./build/yolov8n data/models/yolov8n_weights.bin data/pipeline/input.bin data/pipeline/output.bin 20
taskset -c 2 python baseline/infer.py --model data/models/yolov8n.onnx --source baseline/bus640.png \
        --bench 20 --no-show --threads 1                # OpenCV: "forward" = net.setInput + net.forward
```

`yolov8n` runs one warm-up pass, which allocates all buffers, and then N timed passes. It prints the median for each module, the per-image total and a split by kernel. Cycles are TSC ticks × 3.4/2.4, the same convention as the report. The format looks like this (numbers come from a different Xeon, not ece028; off ece028 it also prints `warning: TSC runs at ... GHz` first):

```
wrote data/pipeline/output.bin (1x84x8400), 63 convs

YOLOv8n pipeline, 1 thread, median of 20 runs. TSC 2.10 GHz; cycles = TSC ticks x 3.4/2.4
group             ms    Mcycles    GFLOP  FLOPs/cycle
input          4.475      13.31    0.000          0.0
model.0        2.492       7.41    0.088         11.9
model.1        3.477      10.34    0.236         22.8
...
model.22      44.386     132.05    3.621         27.4
total        124.651     370.84    8.743         23.6
total: median 124.65 ms, min 107.50 ms, mean 125.22 ms per image

by kernel (median ms, % of total):
  3x3 s1   conv3x3_s1_v2 (Om), SiLU fused              67.381   54.1%
  3x3 s2   kernel_v3 (O'Malley), conv only             17.360   13.9%
  3x3 s2   bias + silu() (glue + Simon)                 2.556    2.1%
  1x1      conv1x1_6x16 + packing + silu() (Simon)     26.993   21.7%
  SPPF     sppf_pool_v2 (3 pools + concat)              0.176    0.1%
  DFL      softmax() (Simon)                            0.446    0.4%
  glue (layout, upsample, concat, add, decode)          9.740    7.8%
```

Compare the pipeline's `total: median` with the `median` inside OpenCV's `[bench] ... forward mean X ms (min Y, median Z)` line (not the mean). `input` is the NCHW → NCHW8c conversion of the image (`nchw_to_blk`, `src/layout.cpp`). OpenCV's forward includes the equivalent work, so it is part of our total.
