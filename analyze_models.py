"""Анализ обученных моделей: метрики, PR-кривые, матрицы ошибок, примеры детекций.

Модели четырёх семейств: YOLO (YOLOv5su, YOLOv8n, YOLOv8s, YOLO11n), RT-DETR,
SSD (SSDlite320, SSD300) и Faster R-CNN. Для моделей разных библиотек метрики
считаются по одной и той же процедуре (жадное сопоставление по IoU).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

ROOT = Path("/workspace/university_assignments/nir")
DATA = ROOT / "dataset"
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)

YOLO_MODELS = ["yolov5su", "yolov8n", "yolov8s", "yolo11n"]
OTHER_MODELS = ["ssdlite320", "ssd300_vgg16", "fasterrcnn_mobilenet320"]
MODELS = YOLO_MODELS + OTHER_MODELS
TV_NAMES = {"ssdlite320", "ssd300_vgg16", "fasterrcnn_mobilenet320"}
LABELS = {
    "yolov5su": "YOLOv5su",
    "yolov8n": "YOLOv8n",
    "yolov8s": "YOLOv8s",
    "yolo11n": "YOLO11n",
    "ssdlite320": "SSDlite320",
    "ssd300_vgg16": "SSD300",
    "fasterrcnn_mobilenet320": "Faster R-CNN",
}
FAMILY = {
    "yolov5su": "YOLO", "yolov8n": "YOLO", "yolov8s": "YOLO", "yolo11n": "YOLO",
    "ssdlite320": "SSD", "ssd300_vgg16": "SSD",
    "fasterrcnn_mobilenet320": "Faster R-CNN",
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
CONF = 0.25
WIDTH = 6.1

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
})


def load_gt(image_path: Path):
    width, height = Image.open(image_path).size
    rows = (DATA / "valid" / "labels" / f"{image_path.stem}.txt").read_text().strip().splitlines()
    boxes = []
    for row in rows:
        _, xc, yc, w, h = [float(v) for v in row.split()[:5]]
        boxes.append([(xc - w / 2) * width, (yc - h / 2) * height,
                      (xc + w / 2) * width, (yc + h / 2) * height])
    return np.array(boxes, dtype=float)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def predict_boxes(name: str, image_paths: list[Path]):
    weight = ROOT / "runs" / name / "weights" / "best.pt"
    if name in TV_NAMES:
        import train_other_models as tom
        model = tom.TV_MODELS[name]["builder"]()
        state = torch.load(weight, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return tom.predict_tv(model, image_paths, score_low=0.001)
    model = YOLO(str(weight))
    results = model.predict([str(p) for p in image_paths], imgsz=320, conf=0.001, iou=0.7,
                            device="cpu", verbose=False)
    boxes = [r.boxes.xyxy.cpu().numpy() for r in results]
    confs = [r.boxes.conf.cpu().numpy() for r in results]
    return boxes, confs


valid_images = sorted((DATA / "valid" / "images").glob("*.jpg"))
gt_boxes = [load_gt(p) for p in valid_images]

pr_data = {}
custom = {}

for name in MODELS:
    pred_boxes, pred_confs = predict_boxes(name, valid_images)
    scores, is_tp = [], []
    tp_25 = fp_25 = 0
    for image_boxes, boxes, confs in zip(gt_boxes, pred_boxes, pred_confs):
        order = np.argsort(-confs)
        boxes, confs = boxes[order], confs[order]
        gt_left = list(range(len(image_boxes)))
        matrix = iou_matrix(boxes, image_boxes)
        for index, conf in enumerate(confs):
            best_iou, best_gt = 0.0, None
            for gt_index in gt_left:
                if matrix[index, gt_index] > best_iou:
                    best_iou, best_gt = matrix[index, gt_index], gt_index
            matched = best_iou >= 0.5 and best_gt is not None
            scores.append(float(conf))
            is_tp.append(bool(matched))
            if conf >= CONF:
                if matched:
                    tp_25 += 1
                else:
                    fp_25 += 1
            if matched:
                gt_left.remove(best_gt)

    total_gt = int(sum(len(b) for b in gt_boxes))
    fn_25 = total_gt - tp_25
    scores = np.array(scores)
    is_tp = np.array(is_tp)
    order = np.argsort(-scores)
    scores, is_tp = scores[order], is_tp[order]
    cum_tp = np.cumsum(is_tp)
    cum_fp = np.cumsum(~is_tp)
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / max(total_gt, 1)
    recall_grid = np.linspace(0, 1, 101)
    interp = [precision[recall >= r].max() if np.any(recall >= r) else 0.0 for r in recall_grid]
    ap50 = float(np.mean(interp))
    pr_data[name] = {
        "precision": precision[::5].round(4).tolist(),
        "recall": recall[::5].round(4).tolist(),
        "ap50": ap50,
    }
    custom[name] = {
        "tp": int(tp_25), "fp": int(fp_25), "fn": int(fn_25),
        "precision": round(tp_25 / max(tp_25 + fp_25, 1), 4),
        "recall": round(tp_25 / max(tp_25 + fn_25, 1), 4),
        "f1": round(2 * tp_25 / max(2 * tp_25 + fp_25 + fn_25, 1), 4),
        "conf": CONF,
        "gt": int(sum(len(b) for b in gt_boxes)),
        "ap50_custom": round(ap50, 4),
    }
    print(name, custom[name], flush=True)

(ROOT / "results" / "pr_curves.json").write_text(json.dumps(pr_data, indent=2), encoding="utf-8")
(ROOT / "results" / "custom_metrics.json").write_text(json.dumps(custom, indent=2), encoding="utf-8")

summary = json.loads((ROOT / "results" / "training_summary_all.json").read_text(encoding="utf-8"))

# лучшая модель каждого семейства по mAP@0,5:0,95
families = ["YOLO", "SSD", "Faster R-CNN"]
best_by_family = {}
for family in families:
    members = [m for m in MODELS if FAMILY[m] == family]
    best_by_family[family] = max(members, key=lambda m: summary[m]["map50_95"])
print("лучшие по семействам:", best_by_family)

# PR-кривые лучших моделей семейств (ширина 15,5 см, врезка-увеличение)
fig, axis = plt.subplots(figsize=(WIDTH, 4.3), dpi=200)
for family in families:
    name = best_by_family[family]
    axis.plot(pr_data[name]["recall"], pr_data[name]["precision"],
              label=f"{LABELS[name]} (AP50 = {pr_data[name]['ap50']:.3f})".replace(".", ","),
              color=COLORS[name], linewidth=1.9, linestyle=STYLES[name])
axis.set_xlabel("Полнота (Recall)")
axis.set_ylabel("Точность (Precision)")
axis.set_xlim(0, 1)
axis.set_ylim(0, 1.02)
axis.grid(alpha=0.3)
axis.legend(loc="lower left", framealpha=0.95, fontsize=10)
for target in (axis.xaxis, axis.yaxis):
    target.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
inset = axis.inset_axes([0.44, 0.30, 0.34, 0.36])
for family in families:
    name = best_by_family[family]
    inset.plot(pr_data[name]["recall"], pr_data[name]["precision"], color=COLORS[name],
               linewidth=1.3, linestyle=STYLES[name])
inset.set_xlim(0.90, 1.0)
inset.set_ylim(0.90, 1.002)
inset.grid(alpha=0.3)
inset.tick_params(labelsize=8.5)
inset.set_title("увеличено", fontsize=9.5)
axis.indicate_inset_zoom(inset, edgecolor="#777777", alpha=0.8)
plt.tight_layout()
plt.savefig(OUT / "fig06_pr_curves.png", dpi=200)
plt.close()

# Матрицы ошибок лучших моделей семейств (2x2, четвёртая панель скрыта)
fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.2), dpi=200)
axes.ravel()[-1].axis("off")
for axis, family in zip(axes.ravel(), families):
    name = best_by_family[family]
    item = custom[name]
    matrix = np.array([[item["tp"], item["fn"]], [item["fp"], 0]])
    axis.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        label = "–" if (row == 1 and col == 1) else str(value)
        axis.text(col, row, label, ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "black", fontsize=14)
    axis.set_xticks([0, 1], ["таблетка", "фон"], fontsize=10.5)
    axis.set_yticks([0, 1], ["таблетка", "фон"], fontsize=10.5)
    axis.set_title(LABELS[name], fontsize=12)
    axis.set_xlabel("Предсказано")
    if family in ("YOLO", "SSD"):
        axis.set_ylabel("Истина")
plt.tight_layout()
plt.savefig(OUT / "fig07_confusion.png", dpi=200)
plt.close()

# Примеры детекций лучшей модели по mAP@0,5:0,95
best_name = max(summary, key=lambda key: summary[key]["map50_95"])
picks = [valid_images[i] for i in (0, 5, 11, 17)]
if best_name in TV_NAMES:
    import train_other_models as tom
    model = tom.TV_MODELS[best_name]["builder"]()
    model.load_state_dict(torch.load(ROOT / "runs" / best_name / "weights" / "best.pt",
                                     map_location="cpu", weights_only=True))
    boxes_list, confs_list = tom.predict_tv(model, picks, score_low=0.25)
else:
    model = YOLO(str(ROOT / "runs" / best_name / "weights" / "best.pt"))
    res = model.predict([str(p) for p in picks], imgsz=320, conf=0.25, device="cpu", verbose=False)
    boxes_list = [r.boxes.xyxy.cpu().numpy() for r in res]

fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), dpi=200)
for axis, image_path, boxes in zip(axes.ravel(), picks, boxes_list):
    array = np.array(Image.open(image_path).convert("RGB"))
    for x1, y1, x2, y2 in boxes:
        axis.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#d62728", linewidth=1.6))
    axis.imshow(array)
    axis.set_title(f"{image_path.name}: {len(boxes)} табл.", fontsize=10)
    axis.axis("off")
plt.tight_layout()
plt.savefig(OUT / "fig08_detections.png", dpi=200)
plt.close()

(ROOT / "results" / "best_model.txt").write_text(best_name, encoding="utf-8")
(ROOT / "results" / "best_by_family.json").write_text(
    json.dumps({"best": best_name, "by_family": best_by_family}, ensure_ascii=False, indent=2),
    encoding="utf-8")
print("лучшая модель по mAP50-95:", best_name)
