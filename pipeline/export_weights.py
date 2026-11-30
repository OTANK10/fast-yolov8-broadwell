#!/usr/bin/env python3
"""Dump every Conv of the exported yolov8n ONNX (BatchNorm already folded) for the C++ pipeline.

    python pipeline/export_weights.py data/models/yolov8n.onnx data/models/yolov8n_weights.bin

Record per Conv, in graph order (little-endian):
    char name[48]   ultralytics module name, e.g. "model.2.m.0.cv1", "model.22.cv3.1.2"
    int32 K, C, R, S, stride, pad, silu    silu = 1 if the Conv feeds Sigmoid+Mul (SiLU)
    float32 weight[K*C*R*S] (OIHW), float32 bias[K]
The Detect head's DFL conv (fixed weights 0..15, no bias) is skipped: the pipeline does that sum itself.
"""
import struct
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def module_name(node_name):
    # "/model.2/m.0/cv1/conv/Conv" -> "model.2.m.0.cv1";  "/model.22/cv2.0/cv2.0.2/Conv" -> "model.22.cv2.0.2"
    parts = [p for p in node_name.strip("/").split("/") if p not in ("conv", "Conv")]
    if len(parts) == 3 and parts[2].startswith(parts[1] + "."):  # Detect: cv2.0/cv2.0.1 -> cv2.0.1
        parts = [parts[0], parts[2]]
    return ".".join(parts)


def main(onnx_path, out_path):
    model = onnx.load(onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n.op_type)
    n_out = 0
    with open(out_path, "wb") as f:
        for n in model.graph.node:
            if n.op_type != "Conv" or "dfl" in n.name:
                continue
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            w = inits[n.input[1]].astype(np.float32)
            b = inits[n.input[2]].astype(np.float32) if len(n.input) > 2 else np.zeros(w.shape[0], np.float32)
            K, C, R, S = w.shape
            assert a.get("group", 1) == 1 and len(set(a["strides"])) == 1 and len(set(a["pads"])) == 1
            silu = int("Sigmoid" in consumers.get(n.output[0], []))
            name = module_name(n.name)
            f.write(struct.pack("<48s7i", name.encode(), K, C, R, S, a["strides"][0], a["pads"][0], silu))
            f.write(np.ascontiguousarray(w).tobytes())
            f.write(np.ascontiguousarray(b).tobytes())
            n_out += 1
    print("wrote %d convs to %s" % (n_out, out_path))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
