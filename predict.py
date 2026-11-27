#!/usr/bin/env python3
"""Standalone inference for the released SAH+SRKM checkpoint.

Usage:
    python predict.py --image examples/sample.jpg --out output.jpg

The checkpoint contains a custom SRKMNeck module. Importing ``src/srkm.py``
before ``YOLO(...)`` is therefore required for PyTorch deserialisation; this
script does it automatically.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
for p in (SRC, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402  (srkm importable beforehand)

try:
    from sah_pairs import auto_pairs
except Exception:
    auto_pairs = lambda names: []


def load_names(path):
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    n = d["names"]
    if isinstance(n, dict):
        n = [n[k] for k in sorted(n, key=lambda x: int(x))]
    return n


def main():
    ap = argparse.ArgumentParser(description="SAH+SRKM instance-segmentation inference")
    ap.add_argument("--image", required=True, help="path to an input image")
    ap.add_argument("--weights", default=os.path.join(ROOT, "src", "best.pt"))
    ap.add_argument("--names", default=os.path.join(ROOT, "configs", "classes.yaml"))
    ap.add_argument("--out", default="output.jpg", help="path of the annotated image")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    names = load_names(a.names)
    pairs = auto_pairs(names)
    side = {}
    for left, right in pairs:
        side[left] = "left"
        side[right] = "right"

    model = YOLO(a.weights)
    results = model.predict(source=a.image, conf=a.conf, device=a.device,
                            verbose=False, save=False)
    r = results[0]
    r.save(a.out)

    dets = []
    if r.boxes is not None:
        for i, box in enumerate(r.boxes):
            cls = int(box.cls.item())
            label = names[cls] if cls < len(names) else str(cls)
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            dets.append({
                "id": i + 1,
                "part": label,
                "side": side.get(label, "unpaired"),
                "confidence": round(float(box.conf.item()), 4),
                "bbox": [x1, y1, x2, y2],
                "has_mask": bool(r.masks is not None),
            })
    out = {"image": a.image, "num_instances": len(dets), "detections": dets,
           "annotated_image": a.out}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
