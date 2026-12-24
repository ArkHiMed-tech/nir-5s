"""Обучение детекторов семейств SSD и Faster R-CNN (torchvision).

Единые условия с YOLO: 15 эпох, вход 300–320 пикселей, перенос обучения с весов COCO,
CPU (8 потоков). Метрики на валидации считаются по той же процедуре, что и для YOLO
(жадное сопоставление по IoU, AP50 и mAP@0,5:0,95), чтобы сравнение было корректным.

Запуск:
    /usr/bin/python3 train_other_models.py ssdlite320 ssd300_vgg16 fasterrcnn_mobilenet320
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    SSD300_VGG16_Weights,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    ssdlite320_mobilenet_v3_large,
    ssd300_vgg16,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path("/workspace/university_assignments/nir")
DATA_DIR = ROOT / "dataset"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SUMMARY_OTHER = RESULTS / "training_summary_other.json"
EPOCHS = int(os.environ.get("NIR_EPOCHS", "15"))
BATCH = 4
SEED = 42
CONF = 0.25
SCORE_LOW = 0.001
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------- данные
class PillsDataset(Dataset):
    def __init__(self, split: str):
        self.images = sorted((DATA_DIR / split / "images").glob("*.jpg"))
        self.labels = DATA_DIR / split / "labels"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        image = Image.open(path).convert("RGB")
        width, height = image.size
        boxes, labels = [], []
        text = (self.labels / f"{path.stem}.txt").read_text(encoding="utf-8").strip()
        for row in text.splitlines():
            parts = row.split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = [float(v) for v in parts[:5]]
            x1, x2 = (xc - w / 2) * width, (xc + w / 2) * width
            y1, y2 = (yc - h / 2) * height, (yc + h / 2) * height
            boxes.append([max(x1, 0.0), max(y1, 0.0), min(x2, width), min(y2, height)])
            labels.append(1)  # один класс: таблетка
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return TF.to_tensor(image), target


def collate(batch):
    return [item[0] for item in batch], [item[1] for item in batch]


# ---------------------------------------------------------------- метрики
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


def average_precision(scores: np.ndarray, is_tp: np.ndarray, total_gt: int) -> float:
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    is_tp = is_tp[order]
    cum_tp = np.cumsum(is_tp)
    cum_fp = np.cumsum(~is_tp)
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / max(total_gt, 1)
    grid = np.linspace(0, 1, 101)
    interp = [precision[recall >= r].max() if np.any(recall >= r) else 0.0 for r in grid]
    return float(np.mean(interp))


def metrics_from_predictions(pred_boxes, pred_scores, gt_boxes) -> dict:
    """mAP@0,5, mAP@0,5:0,95 и P/R/F1 при пороге уверенности CONF."""
    total_gt = int(sum(len(b) for b in gt_boxes))
    ap_by_iou = {}
    tp25 = fp25 = 0
    for threshold in IOU_THRESHOLDS:
        scores, flags = [], []
        for boxes, confs, gt in zip(pred_boxes, pred_scores, gt_boxes):
            order = np.argsort(-confs)
            boxes, confs = boxes[order], confs[order]
            left = list(range(len(gt)))
            matrix = iou_matrix(boxes, gt)
            for row, conf in enumerate(confs):
                best, best_gt = 0.0, None
                for gt_index in left:
                    if matrix[row, gt_index] > best:
                        best, best_gt = matrix[row, gt_index], gt_index
                matched = best >= threshold and best_gt is not None
                scores.append(float(conf))
                flags.append(bool(matched))
                if threshold == 0.5 and conf >= CONF:
                    if matched:
                        tp25 += 1
                    else:
                        fp25 += 1
                if matched:
                    left.remove(best_gt)
        ap_by_iou[threshold] = average_precision(np.array(scores), np.array(flags), total_gt)
    fn25 = total_gt - tp25
    precision = tp25 / max(tp25 + fp25, 1)
    recall = tp25 / max(tp25 + fn25, 1)
    return {
        "map50": ap_by_iou[0.5],
        "map50_95": float(np.mean([ap_by_iou[t] for t in IOU_THRESHOLDS])),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "tp": tp25,
        "fp": fp25,
        "fn": fn25,
        "gt": total_gt,
        "ap50_by_conf": ap_by_iou[0.5],
    }


def load_gt_boxes(split: str):
    image_paths = sorted((DATA_DIR / split / "images").glob("*.jpg"))
    gts = []
    for path in image_paths:
        width, height = Image.open(path).size
        rows = (DATA_DIR / split / "labels" / f"{path.stem}.txt").read_text(encoding="utf-8").strip()
        boxes = []
        for row in rows.splitlines():
            _, xc, yc, w, h = [float(v) for v in row.split()[:5]]
            boxes.append([(xc - w / 2) * width, (yc - h / 2) * height,
                          (xc + w / 2) * width, (yc + h / 2) * height])
        gts.append(np.array(boxes, dtype=float))
    return image_paths, gts


def predict_tv(model, image_paths, score_low: float = SCORE_LOW):
    model.eval()
    pred_boxes, pred_scores = [], []
    with torch.no_grad():
        for path in image_paths:
            tensor = TF.to_tensor(Image.open(path).convert("RGB"))
            out = model([tensor])[0]
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            keep = scores >= score_low
            pred_boxes.append(boxes[keep])
            pred_scores.append(scores[keep])
    return pred_boxes, pred_scores


# ---------------------------------------------------------------- модели
def _replace_last_conv(sequence: nn.Sequential, out_channels: int):
    index = max(i for i, module in enumerate(sequence) if isinstance(module, nn.Conv2d))
    old = sequence[index]
    new = nn.Conv2d(old.in_channels, out_channels, old.kernel_size, old.stride,
                    old.padding, old.dilation, old.groups, old.bias is not None)
    nn.init.normal_(new.weight, std=0.01)
    if new.bias is not None:
        nn.init.zeros_(new.bias)
    sequence[index] = new


def build_ssd(builder, weights, num_classes: int = 2):
    """SSD с заменой классификационной головы на 2 класса (фон + таблетка)."""
    model = builder(weights=weights)
    head = model.head.classification_head
    old_classes = head.num_columns
    head.num_columns = num_classes
    for index, module in enumerate(head.module_list):
        if isinstance(module, nn.Conv2d):
            old = module
            new = nn.Conv2d(old.in_channels, old.out_channels // old_classes * num_classes,
                            kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
            nn.init.normal_(new.weight, std=0.01)
            nn.init.zeros_(new.bias)
            head.module_list[index] = new
            continue
        last_index = max(i for i, item in enumerate(module) if isinstance(item, nn.Conv2d))
        old = module[last_index]
        new = nn.Conv2d(old.in_channels, old.out_channels // old_classes * num_classes,
                        old.kernel_size, old.stride, old.padding)
        nn.init.normal_(new.weight, std=0.01)
        nn.init.zeros_(new.bias)
        module[last_index] = new
    return model


def build_fasterrcnn():
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


TV_MODELS = {
    "ssdlite320": {
        "title": "SSDlite320 (MobileNetV3)",
        "lr": 0.01,
        "builder": lambda: build_ssd(ssdlite320_mobilenet_v3_large,
                                     SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
        "imgsz": 320,
        "family": "SSD",
    },
    "ssd300_vgg16": {
        "title": "SSD300 (VGG16)",
        "lr": 0.002,
        "builder": lambda: build_ssd(ssd300_vgg16, SSD300_VGG16_Weights.DEFAULT),
        "imgsz": 300,
        "family": "SSD",
    },
    "fasterrcnn_mobilenet320": {
        "title": "Faster R-CNN (MobileNetV3, 320)",
        "lr": 0.01,
        "builder": build_fasterrcnn,
        "imgsz": 320,
        "family": "Faster R-CNN",
    },
}


def loss_components(name: str, sums: dict) -> tuple[float, float]:
    if name.startswith("ssd"):
        return sums.get("bbox_regression", 0.0), sums.get("classification", 0.0)
    return (sums.get("loss_box_reg", 0.0) + sums.get("loss_rpn_box_reg", 0.0),
            sums.get("loss_classifier", 0.0) + sums.get("loss_objectness", 0.0))


def train_tv(name: str, config: dict, train_ds: PillsDataset, valid_imgs, valid_gt, summary: dict):
    print(f"\n=========== {name} ===========", flush=True)
    model = config["builder"]()
    params = sum(p.numel() for p in model.parameters())
    loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=0)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=config.get("lr", 0.01), momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    run_dir = RUNS / name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    rows = []
    best_value = -1.0
    started = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_start = time.time()
        sums: dict = {}
        for images, targets in loader:
            loss_dict = model(images, targets)
            loss = sum(value for value in loss_dict.values())
            optimizer.zero_grad()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            for key, value in loss_dict.items():
                sums[key] = sums.get(key, 0.0) + float(value)
        scheduler.step()
        box_loss, cls_loss = loss_components(name, sums)
        pred_boxes, pred_scores = predict_tv(model, valid_imgs)
        metric = metrics_from_predictions(pred_boxes, pred_scores, valid_gt)
        row = [epoch, round(time.time() - started, 1), round(box_loss, 5), round(cls_loss, 5),
               round(metric["precision"], 5), round(metric["recall"], 5),
               round(metric["map50"], 5), round(metric["map50_95"], 5)]
        rows.append(row)
        print(f"{name} эпоха {epoch}/{EPOCHS}: loss {box_loss:.3f}/{cls_loss:.3f}, "
              f"mAP50 {metric['map50']:.4f}, mAP50-95 {metric['map50_95']:.4f}, "
              f"{time.time() - epoch_start:.1f} с", flush=True)
        if metric["map50_95"] > best_value:
            best_value = metric["map50_95"]
            torch.save(model.state_dict(), run_dir / "weights" / "best.pt")

    elapsed = time.time() - started
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "time", "train/box_loss", "train/cls_loss",
                         "metrics/precision(B)", "metrics/recall(B)",
                         "metrics/mAP50(B)", "metrics/mAP50-95(B)"])
        writer.writerows(rows)

    # финальная оценка лучших весов и скорость инференса
    model.load_state_dict(torch.load(run_dir / "weights" / "best.pt", weights_only=True))
    pred_boxes, pred_scores = predict_tv(model, valid_imgs)
    metric = metrics_from_predictions(pred_boxes, pred_scores, valid_gt)
    model.eval()
    with torch.no_grad():
        model([TF.to_tensor(Image.open(valid_imgs[0]).convert("RGB"))])
        t0 = time.time()
        for path in valid_imgs:
            model([TF.to_tensor(Image.open(path).convert("RGB"))])
        inference_ms = (time.time() - t0) * 1000 / len(valid_imgs)

    summary[name] = {
        "epochs": EPOCHS,
        "imgsz": config["imgsz"],
        "train_seconds": round(elapsed, 1),
        "precision": metric["precision"],
        "recall": metric["recall"],
        "map50": metric["map50"],
        "map50_95": metric["map50_95"],
        "params": params,
        "family": config["family"],
        "speed_ms": {"preprocess": 0.0, "inference": inference_ms, "loss": 0.0, "postprocess": 0.0},
    }
    SUMMARY_OTHER.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(name, json.dumps(summary[name], ensure_ascii=False), flush=True)


def main(targets: list[str]):
    summary = {}
    if SUMMARY_OTHER.exists():
        summary = json.loads(SUMMARY_OTHER.read_text(encoding="utf-8"))
    train_ds = PillsDataset("train")
    valid_imgs, valid_gt = load_gt_boxes("valid")
    for name in targets:
        if name in TV_MODELS:
            train_tv(name, TV_MODELS[name], train_ds, valid_imgs, valid_gt, summary)
        else:
            raise SystemExit(f"неизвестная модель: {name}")
    print("\nготово:", SUMMARY_OTHER)


if __name__ == "__main__":
    args = sys.argv[1:] or list(TV_MODELS)
    main(args)
