"""Объединение сводок обучения YOLO и других семейств в общие файлы results/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/workspace/university_assignments/nir")
RESULTS = ROOT / "results"

yolo = json.loads((RESULTS / "training_summary.json").read_text(encoding="utf-8"))
other_path = RESULTS / "training_summary_other.json"
other = json.loads(other_path.read_text(encoding="utf-8")) if other_path.exists() else {}

all_summary = {}
for name, item in {**yolo, **other}.items():
    all_summary[name] = dict(item)
    all_summary[name].setdefault("family", "YOLO")
(RESULTS / "training_summary_all.json").write_text(
    json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")

info = json.loads((RESULTS / "model_info.json").read_text(encoding="utf-8"))
all_info = {}
for name, item in info.items():
    all_info[name] = {**item, "family": "YOLO"}
for name, item in other.items():
    all_info[name] = {
        "layers": None,
        "params": item["params"],
        "gflops_640": None,
        "family": item.get("family"),
    }
(RESULTS / "model_info_all.json").write_text(
    json.dumps(all_info, indent=2, ensure_ascii=False), encoding="utf-8")

print("моделей всего:", len(all_summary))
for name, item in all_summary.items():
    print(f"  {name:28s} {item.get('family',''):14s} mAP@0,5:0,95 = {item['map50_95']:.4f}")
