"""Статистика набора medical-pills и иллюстрации для отчёта по НИР."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path("/workspace/university_assignments/nir")
DATA = ROOT / "dataset"
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)

stats = {}
boxes_per_image = {}
areas = []
sizes = []

for split in ("train", "valid"):
    images = sorted((DATA / split / "images").glob("*.jpg"))
    counts = []
    for image_path in images:
        with Image.open(image_path) as image:
            sizes.append(image.size)
        label_path = DATA / split / "labels" / f"{image_path.stem}.txt"
        rows = [line.split() for line in label_path.read_text().strip().splitlines() if line.strip()]
        counts.append(len(rows))
        for row in rows:
            areas.append(float(row[3]) * float(row[4]))
    stats[split] = {
        "images": len(images),
        "objects": int(sum(counts)),
        "objects_per_image_mean": round(float(np.mean(counts)), 2),
        "objects_per_image_min": int(min(counts)),
        "objects_per_image_max": int(max(counts)),
    }
    boxes_per_image[split] = counts

areas = np.array(areas)
stats["box_area_rel"] = {
    "mean": round(float(areas.mean()), 4),
    "median": round(float(np.median(areas)), 4),
    "min": round(float(areas.min()), 5),
    "max": round(float(areas.max()), 4),
}
stats["image_sizes"] = sorted({f"{w}x{h}" for w, h in sizes})
(ROOT / "results" / "dataset_stats.json").write_text(
    json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(stats, indent=2, ensure_ascii=False))

# --- примеры изображений с разметкой ---
train_images = sorted((DATA / "train" / "images").glob("*.jpg"))
picks = [train_images[i] for i in (0, len(train_images) // 3, 2 * len(train_images) // 3, len(train_images) - 1)]
plt.rcParams.update({"font.size": 12, "axes.titlesize": 10.5, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
fig, axes = plt.subplots(2, 2, figsize=(6.1, 5.6), dpi=200)
for axis, image_path in zip(axes.ravel(), picks):
    with Image.open(image_path) as image:
        array = np.array(image.convert("RGB"))
    height, width = array.shape[:2]
    label = DATA / "train" / "labels" / f"{image_path.stem}.txt"
    for line in label.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = parts[:5]
        xc, yc, w, h = float(xc) * width, float(yc) * height, float(w) * width, float(h) * height
        axis.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, edgecolor="#2ca02c", linewidth=1.5))
    axis.imshow(array)
    axis.set_title(image_path.name, fontsize=10.5)
    axis.axis("off")
plt.tight_layout()
plt.savefig(OUT / "fig01_dataset_examples.png", dpi=200)
plt.close()

# --- распределения ---
fig, axes = plt.subplots(2, 1, figsize=(6.1, 4.6), dpi=200)
axes[0].hist([boxes_per_image["train"], boxes_per_image["valid"]], bins=range(0, 40, 2),
             label=["обучающая", "валидационная"], color=["#3182bd", "#e6550d"])
axes[0].set_xlabel("Число объектов на изображении")
axes[0].set_ylabel("Число изображений")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_title("а) распределение по числу объектов")
axes[1].hist(areas * 100, bins=30, color="#3182bd")
axes[1].set_xlabel("Относительная площадь объекта, % кадра")
axes[1].set_ylabel("Число объектов")
axes[1].set_title("б) распределение по площади")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "fig02_dataset_distribution.png", dpi=200)
plt.close()
print("рисунки сохранены в", OUT)
