"""Обучение и оценка четырёх детекторов YOLO на наборе medical-pills (CPU)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path("/workspace/university_assignments/nir")
DATA = Path("/root/nir_data/data.yaml")
RUNS = ROOT / "runs"
MODELS = [
    ("yolov5su", "weights/yolov5su.pt"),
    ("yolov8n", "weights/yolov8n.pt"),
    ("yolov8s", "weights/yolov8s.pt"),
    ("yolo11n", "weights/yolo11n.pt"),
]
EPOCHS = 15
IMGSZ = 320

summary = {}
out = ROOT / "results" / "training_summary.json"
out.parent.mkdir(exist_ok=True)

for name, weight in MODELS:
    print(f"\n=========== {name} ===========", flush=True)
    started = time.time()
    model = YOLO(str(ROOT / weight))
    model.train(
        data=str(DATA),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=16,
        device="cpu",
        workers=8,
        project=str(RUNS),
        name=name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        cos_lr=True,
        patience=20,
        plots=True,
        verbose=False,
    )
    elapsed = time.time() - started
    metrics = model.val(data=str(DATA), imgsz=IMGSZ, device="cpu", plots=True,
                        project=str(RUNS), name=f"{name}_val", exist_ok=True,
                        verbose=False)
    box = metrics.box
    summary[name] = {
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "train_seconds": round(elapsed, 1),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "fitness": float(metrics.fitness),
        "params": sum(p.numel() for p in model.model.parameters()),
        "speed_ms": {k: float(v) for k, v in metrics.speed.items()},
    }
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(name, json.dumps(summary[name], ensure_ascii=False), flush=True)

print("\nготово:", out)
