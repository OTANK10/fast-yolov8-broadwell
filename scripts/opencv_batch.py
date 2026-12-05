#!/usr/bin/env python3
"""OpenCV DNN on N images with T threads, two ways (the baseline for scripts/vs_opencv_sweep.sh):
  batched     one forward on an N x 3 x 640 x 640 blob (model exported with batch N baked in)
  sequential  N forwards of the batch-1 model, one after another
Same input as our pipeline (data/pipeline/input.bin, repeated N times). Prints CSV rows:
  images,threads,batched_ms,sequential_ms,max_abs_diff   (times for all N images, median of --reps)

  python scripts/opencv_batch.py --ns 2 4 8 16 32 --threads 20 --reps 5
"""
import argparse, os, subprocess, sys, time
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--ns", type=int, nargs="+", required=True)
ap.add_argument("--threads", type=int, default=20)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--models", default="data/models/batch")
a = ap.parse_args()
cv2.setNumThreads(a.threads)
os.makedirs(a.models, exist_ok=True)
x = np.fromfile("data/pipeline/input.bin", dtype=np.float32).reshape(1, 3, 640, 640)

def med(f, reps):
    f(); f()  # warm-up
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return 1e3 * sorted(t)[len(t) // 2]

net1 = cv2.dnn.readNetFromONNX("data/models/yolov8n.onnx")
net1.setInput(x); ref = net1.forward().copy()
print("images,threads,batched_ms,sequential_ms,max_abs_diff")
for n in a.ns:
    path = f"{a.models}/yolov8n_b{n}.onnx"
    if not os.path.exists(path):  # export once, from the same .pt as the batch-1 model
        subprocess.run([sys.executable, "baseline/export_onnx.py", "--weights", "data/models/yolov8n.pt",
                        "--batch", str(n), "--out", path], check=True, stdout=subprocess.DEVNULL)
    net = cv2.dnn.readNetFromONNX(path)
    xb = np.ascontiguousarray(np.repeat(x, n, 0))
    def batched():
        net.setInput(xb); return net.forward()
    out = batched()
    diff = float(np.abs(out - ref).max())  # every image in the batch must match the batch-1 output
    def sequential():
        for _ in range(n):
            net1.setInput(x); net1.forward()
    print(f"{n},{a.threads},{med(batched, a.reps):.3f},{med(sequential, a.reps):.3f},{diff:.3g}", flush=True)
