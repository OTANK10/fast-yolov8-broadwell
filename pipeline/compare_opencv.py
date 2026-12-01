#!/usr/bin/env python3
"""Run OpenCV DNN and our pipeline (build/yolov8n) on the same image and compare.

    python pipeline/compare_opencv.py [--model data/models/yolov8n.onnx] [--source baseline/bus640.png]

Checks the raw [1, 84, 8400] output (max abs / max rel error) and the detections after
baseline/infer.py's own postprocess (conf 0.25, NMS IoU 0.7): same classes, boxes within
1 px, scores within 1e-3. Exits 1 if the detections do not match.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "baseline"))
from infer import COCO_NAMES, YOLOv8CV  # noqa: E402  (the baseline's preprocess + postprocess)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.path.join(ROOT, "data/models/yolov8n.onnx"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "data/models/yolov8n_weights.bin"))
    ap.add_argument("--source", default=os.path.join(ROOT, "baseline/bus640.png"))
    ap.add_argument("--bin", default=os.path.join(ROOT, "build/yolov8n"))
    ap.add_argument("--workdir", default=os.path.join(ROOT, "data/pipeline"))
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        subprocess.check_call([sys.executable, os.path.join(ROOT, "pipeline/export_weights.py"),
                               args.model, args.weights])
    os.makedirs(args.workdir, exist_ok=True)
    cv2.setNumThreads(1)

    yolo = YOLOv8CV(args.model)
    img = cv2.imread(args.source)
    if img is None:
        sys.exit("cannot read %s" % args.source)
    blob, r, padx, pady = yolo.preprocess(img)
    in_path = os.path.join(args.workdir, "input.bin")
    out_path = os.path.join(args.workdir, "output.bin")
    np.ascontiguousarray(blob, np.float32).tofile(in_path)

    yolo.net.setInput(blob)
    ref = yolo.net.forward()                                  # OpenCV DNN, [1, 84, 8400]
    subprocess.check_call([args.bin, args.weights, in_path, out_path, "0"])
    ours = np.fromfile(out_path, np.float32).reshape(ref.shape)

    err = np.abs(ours - ref)
    print("output %s: max abs err %.3g (boxes, px: %.3g; class scores: %.3g)"
          % (ref.shape, err.max(), err[0, :4].max(), err[0, 4:].max()))
    big = np.abs(ref) >= 1e-2
    rel = (err[big] / np.abs(ref[big])).max()
    print("max rel err %.3g over the %d elements with |ref| >= 1e-2 (box coords and non-tiny scores)"
          % (rel, big.sum()))
    raw_ok = rel <= 1e-3 and err[0, 4:].max() <= 1e-4
    if not raw_ok:
        print("raw output MISMATCH: need max rel err <= 1e-3 and class-score abs err <= 1e-4")

    d_ref = yolo.postprocess(ref, r, padx, pady, img.shape)
    d_our = yolo.postprocess(ours, r, padx, pady, img.shape)
    print("\n%-14s %-16s %-16s %s" % ("class", "score cv / ours", "max box diff px", "box (ours)"))
    ok = len(d_ref) == len(d_our)
    for a, b in zip(d_ref, d_our):
        box_d = max(abs(x - y) for x, y in zip(a[2:], b[2:]))
        same = a[0] == b[0] and abs(a[1] - b[1]) <= 1e-3 and box_d <= 1.0
        ok &= same
        print("%-14s %.4f / %.4f  %-16.4f [%.1f, %.1f, %.1f, %.1f]%s"
              % (COCO_NAMES[b[0]], a[1], b[1], box_d, *b[2:], "" if same else "   <-- MISMATCH"))
    print("\ndetections: OpenCV %d, ours %d -> %s" % (len(d_ref), len(d_our), "MATCH" if ok else "MISMATCH"))
    return 0 if ok and raw_ok else 1


if __name__ == "__main__":
    sys.exit(main())
