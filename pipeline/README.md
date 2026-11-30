# YOLOv8n end to end on our kernels

`build/yolov8n` runs the whole YOLOv8n graph (batch 1, 640x640, FP32, 1 thread) using only the team's kernels, and returns the same `[1, 84, 8400]` tensor as OpenCV DNN's `forward()`. NMS is done by `baseline/infer.py`'s postprocess, for both OpenCV and us.

| Layers | Kernel (unchanged) | How the pipeline calls it |
| --- | --- | --- |
| 32 × 3x3 s1 (C2f bottlenecks, Detect) | `conv3x3_s1_v2`, `src/conv3x3_s1.cpp` (Om, 2x5 tile) | NCHW8c + halo, `pack_weights`, bias + SiLU fused in its epilogue |
| 7 × 3x3 s2 (model.0, 1, 3, 5, 7, 16, 19) | `kernel_v3`, `omalley-kernel-code/kernel.c` (O'Malley, 2x6 tile) | same layout and weights; it computes the conv only, so we add the bias and run `silu()` per output row afterwards |
| 24 × 1x1 (C2f cv1/cv2, SPPF, Detect) | `conv1x1_6x16`, `kernel-micro-bench/conv11/kernel.c` (Simon) | per 6 pixels: pack A (6 x C), C tile starts at the bias, `silu()` on the 6x16 tile, scatter to NCHW8c |
| SiLU after the 1x1 and s2 convs | `silu`, `kernel-micro-bench/silu/kernel.c` (Simon) | see above (none after the Detect head's final 1x1s) |
| model.9 pools | `sppf_pool_v2`, `src/sppf.cpp` | writes `[x, P(x), P²(x), P³(x)]` straight into the cv2 input |
| DFL softmax | `softmax`, `kernel-micro-bench/softmax/kernel.c` (Simon) | `[4 sides][16 bins][8400]`, exactly the ONNX layout |

Glue (`pipeline/yolov8n.cpp`): weight loading and packing, the 1x1 packing loop, upsample, concat, residual add, input/output layout, DFL expectation, box decode and the class sigmoid. `forward()` follows the ultralytics module names `model.0` … `model.22`.

## Build (ece028)

```sh
cd /scratch/$USER/645/fast-yolov8-broadwell && source /scratch/$USER/645/venv/bin/activate
git checkout simon/pipeline
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DYOLO_ENABLE_BROADWELL=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Get the model

Any opset-12 export of `yolov8n.pt` works. Use one of these:

```sh
cp baseline/yolov8n.onnx data/models/yolov8n.onnx                           # the baseline's file, if you have it
(cd data/models && python ../../baseline/export_onnx.py --out yolov8n.onnx)  # or export (needs torch + ultralytics)
python pipeline/export_weights.py data/models/yolov8n.onnx data/models/yolov8n_weights.bin
```

`compare_opencv.py` writes `yolov8n_weights.bin` itself if it is missing. Model files stay in `data/` and are never committed.

## Correctness vs OpenCV DNN

```sh
python pipeline/compare_opencv.py                     # baseline/bus640.png; --source <img> for another image
```

Expected output (measured here: OpenCV 5.0.0):

```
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

The script exits with status 1 if the detections differ (different class, a score off by more than 1e-3, or a box off by more than 1 px).

## Performance vs OpenCV DNN (1 core)

Both measurements use the same image and input blob, 1 thread, core 2. The timed regions exclude file I/O, weight packing and pre/postprocessing.

```sh
python pipeline/compare_opencv.py > /dev/null          # writes data/pipeline/input.bin (the OpenCV blob)
taskset -c 2 ./build/yolov8n data/models/yolov8n_weights.bin data/pipeline/input.bin data/pipeline/output.bin 20
taskset -c 2 python baseline/infer.py --model data/models/yolov8n.onnx --source baseline/bus640.png \
        --bench 20 --no-show --threads 1                # OpenCV: "forward" = net.setInput + net.forward
```

`yolov8n` runs one warm-up pass, which allocates all buffers, and then N timed passes. It prints the median for each module, the per-image total and a split by kernel. Cycles are TSC ticks × 3.4/2.4, the same convention as the report. The format looks like this (numbers come from a different Xeon, not ece028):

```
YOLOv8n pipeline, 1 thread, median of 10 runs. TSC 2.30 GHz; cycles = TSC ticks x 3.4/2.4
group             ms    Mcycles    GFLOP  FLOPs/cycle
input          4.953      16.14    0.000          0.0
model.0        4.340      14.14    0.088          6.3
...
model.22      37.274     121.45    3.621         29.8
total        108.237     352.67    8.743         24.8
total: median 108.24 ms, min 106.40 ms, mean 110.70 ms per image

by kernel (median ms, % of total):
  3x3 s1   conv3x3_s1_v2 (Om), SiLU fused              55.932   51.7%
  3x3 s2   kernel_v3 (O'Malley), conv only             13.997   12.9%
  3x3 s2   bias + silu() (glue + Simon)                 5.362    5.0%
  1x1      conv1x1_6x16 + packing + silu() (Simon)     21.978   20.3%
  SPPF     sppf_pool_v2 (3 pools + concat)              0.186    0.2%
  DFL      softmax() (Simon)                            0.503    0.5%
  glue (layout, upsample, concat, add, decode)         10.279    9.5%
```

Compare the pipeline's `total: median` line with OpenCV's `forward median`. `input` is the NCHW → NCHW8c conversion of the image (`nchw_to_blk`, `src/layout.cpp`). OpenCV's forward includes the equivalent work, so it is part of our total.
