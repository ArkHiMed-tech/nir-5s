"""Графики по результатам обучения: кривые mAP и потерь, сравнение метрик, схема детектора.

Модели четырёх семейств (YOLO, RT-DETR, SSD, Faster R-CNN); ширина рисунков
15,5 см (6,1 дюйма) при вставке 1:1, кегль подписей 11–13 пт.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path("/workspace/university_assignments/nir")
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)
MODELS = ["yolov5su", "yolov8n", "yolov8s", "yolo11n",
          "ssdlite320", "ssd300_vgg16", "fasterrcnn_mobilenet320"]
GROUPS = [("YOLO", ["yolov5su", "yolov8n", "yolov8s", "yolo11n"]),
          ("SSD и Faster R-CNN",
           ["ssdlite320", "ssd300_vgg16", "fasterrcnn_mobilenet320"])]
LABELS = {
    "yolov5su": "YOLOv5su", "yolov8n": "YOLOv8n", "yolov8s": "YOLOv8s", "yolo11n": "YOLO11n",
    "ssdlite320": "SSDlite320", "ssd300_vgg16": "SSD300",
    "fasterrcnn_mobilenet320": "Faster R-CNN",
}
SHORT = {
    "yolov5su": "v5su", "yolov8n": "v8n", "yolov8s": "v8s", "yolo11n": "11n",
    "ssdlite320": "SSDlite", "ssd300_vgg16": "SSD300",
    "fasterrcnn_mobilenet320": "FRCNN",
}
COLORS = {
    "yolov5su": "#1f77b4", "yolov8n": "#ff7f0e", "yolov8s": "#2ca02c", "yolo11n": "#d62728",
    "ssdlite320": "#8c564b", "ssd300_vgg16": "#e377c2",
    "fasterrcnn_mobilenet320": "#7f7f7f",
}
STYLES = {
    "yolov5su": "-", "yolov8n": "--", "yolov8s": "-.", "yolo11n": ":",
    "ssdlite320": "--", "ssd300_vgg16": "-.",
    "fasterrcnn_mobilenet320": ":",
}
WIDTH = 6.1

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 11.5, "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 9.5,
})


def read_results(name: str):
    path = ROOT / "runs" / name / "results.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    data = {}
    for key in rows[0].keys():
        stripped = key.strip()
        values = []
        for row in rows:
            raw = row[key]
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                values.append(float("nan"))
        data[stripped] = np.array(values)
    return data


def series(data: dict, kind: str):
    keys = list(data.keys())
    if kind == "map50":
        for key in keys:
            if "mAP50(B)" in key:
                return data[key]
    if kind == "map50_95":
        for key in keys:
            if "mAP50-95(B)" in key:
                return data[key]
    if kind == "box":
        for key in keys:
            if "train/box_loss" in key:
                return data[key]
        parts = [data[key] for key in keys if "giou_loss" in key or "l1_loss" in key]
        if parts:
            total = parts[0].copy()
            for part in parts[1:]:
                total = total + part
            return total / len(parts)
    if kind == "cls":
        for key in keys:
            if "cls_loss" in key:
                return data[key]
    return None


results = {name: read_results(name) for name in MODELS if (ROOT / "runs" / name / "results.csv").exists()}


def comma_axis(fig, axis="y"):
    for ax in fig.axes:
        target = ax.yaxis if axis == "y" else ax.xaxis
        target.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


# --- кривые mAP: 2x2 (строки — семейства, столбцы — метрики) ---
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.8), dpi=200)
titles = {(0, 0): "а) YOLO: mAP@0,5", (0, 1): "б) YOLO: mAP@0,5:0,95",
          (1, 0): "в) другие семейства: mAP@0,5", (1, 1): "г) другие семейства: mAP@0,5:0,95"}
for row, (_group_title, members) in enumerate(GROUPS):
    for col, kind in enumerate(("map50", "map50_95")):
        axis = axes[row][col]
        for name in members:
            data = results.get(name)
            if not data:
                continue
            values = series(data, kind)
            if values is None:
                continue
            axis.plot(data["epoch"] + 1, values, label=LABELS[name], color=COLORS[name],
                      linewidth=1.8, linestyle=STYLES[name])
        axis.set_title(titles[(row, col)])
        axis.set_xlabel("Эпоха")
        axis.set_ylabel("mAP")
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
        axis.legend(loc="lower right", ncol=2, framealpha=0.95)
comma_axis(fig)
plt.tight_layout()
plt.savefig(OUT / "fig04_training_map.png", dpi=200)
plt.close()

# --- потери: 2x2 ---
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.8), dpi=200)
titles = {(0, 0): "а) YOLO: box_loss", (0, 1): "б) YOLO: cls_loss",
          (1, 0): "в) другие семейства: box_loss", (1, 1): "г) другие семейства: cls_loss"}
for row, (_group_title, members) in enumerate(GROUPS):
    for col, kind in enumerate(("box", "cls")):
        axis = axes[row][col]
        for name in members:
            data = results.get(name)
            if not data:
                continue
            values = series(data, kind)
            if values is None:
                continue
            axis.plot(data["epoch"] + 1, values, label=LABELS[name], color=COLORS[name],
                      linewidth=1.7, linestyle=STYLES[name])
        axis.set_title(titles[(row, col)])
        axis.set_xlabel("Эпоха")
        axis.set_ylabel("Значение потери")
        axis.grid(alpha=0.3)
        axis.legend(loc="upper right", ncol=2, framealpha=0.95)
comma_axis(fig)
plt.tight_layout()
plt.savefig(OUT / "fig05_training_loss.png", dpi=200)
plt.close()

# --- сравнение метрик: сетка 2x2 с увеличенными шкалами, все модели ---
summary = json.loads((ROOT / "results" / "training_summary_all.json").read_text(encoding="utf-8"))
models = [m for m in MODELS if m in summary]
panels = [
    ("precision", "а) точность (P)"),
    ("recall", "б) полнота (R)"),
    ("map50", "в) mAP@0,5"),
    ("map50_95", "г) mAP@0,5:0,95"),
]
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.6), dpi=200)
x = np.arange(len(models))
for axis, (key, title) in zip(axes.ravel(), panels):
    values = [summary[name][key] for name in models]
    axis.bar(x, values, color=[COLORS[name] for name in models], width=0.72)
    axis.set_xticks(x, [SHORT[name] for name in models], rotation=35, ha="right", fontsize=9.5)
    axis.set_title(title)
    spread = max(values) - min(values)
    low = min(values) - spread * 0.35 - 0.002
    high = max(values) + spread * 0.45 + 0.004
    axis.set_ylim(low, high)
    axis.tick_params(axis="y", labelsize=9)
    for xi, value in zip(x, values):
        axis.text(xi, value + (high - low) * 0.02, f"{value:.3f}".replace(".", ","),
                  ha="center", va="bottom", fontsize=8, rotation=90)
    axis.grid(axis="y", alpha=0.3)
comma_axis(fig)
fig.text(0.5, 0.005, "шкалы по оси ординат увеличены,\nчтобы различия между моделями были заметны",
         ha="center", va="bottom", fontsize=10, linespacing=1.15)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(OUT / "fig09_metrics_bar.png", dpi=200)
plt.close()

# --- схема одноэтапного детектора ---
fig, axis = plt.subplots(figsize=(WIDTH, 2.7), dpi=200)
axis.set_xlim(0, 10)
axis.set_ylim(0, 3.2)
axis.axis("off")


def box(x, y, w, h, text, color, size=11):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", linewidth=1.5,
                           edgecolor=color, facecolor=color + "22")
    axis.add_patch(patch)
    axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25)


box(0.15, 0.95, 1.85, 1.40, "Входное\nизображение\n320×320×3", "#555555", 10.5)
box(2.45, 0.95, 2.45, 1.40, "Магистраль\n(CSPDarknet,\nC2f, C3k2)", "#1f77b4", 10.5)
box(5.35, 0.95, 2.15, 1.40, "Шея: PAN-FPN\n(три масштаба)", "#2ca02c", 10.5)
box(7.85, 0.95, 2.00, 1.40, "Голова: боксы,\nуверенность,\nкласс", "#d62728", 10)
for x0, x1 in ((2.00, 2.45), (4.90, 5.35), (7.50, 7.85)):
    axis.add_patch(FancyArrowPatch((x0, 1.65), (x1, 1.65), arrowstyle="->",
                                   mutation_scale=13, color="#333333", linewidth=1.3))
axis.text(8.85, 0.50, "Постобработка: NMS", ha="center", fontsize=10)
axis.text(5.0, 2.95, "Одноэтапный детектор YOLO: один проход сети", ha="center", fontsize=12)
plt.tight_layout()
plt.savefig(OUT / "fig03_yolo_scheme.png", dpi=200)
plt.close()
print("готово")
