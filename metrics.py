from typing import List, Tuple

import numpy as np


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    box: [x_c, y_c, w, h] in normalized [0,1]
    Returns IoU in [0,1].
    """
    x1_min = box1[0] - box1[2] / 2
    y1_min = box1[1] - box1[3] / 2
    x1_max = box1[0] + box1[2] / 2
    y1_max = box1[1] + box1[3] / 2

    x2_min = box2[0] - box2[2] / 2
    y2_min = box2[1] - box2[3] / 2
    x2_max = box2[0] + box2[2] / 2
    y2_max = box2[1] + box2[3] / 2

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = max(0.0, x1_max - x1_min) * max(0.0, y1_max - y1_min)
    area2 = max(0.0, x2_max - x2_min) * max(0.0, y2_max - y2_min)

    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def compute_pr_metrics(
    y_true_boxes: List[np.ndarray],
    y_true_labels: List[int],
    y_pred_boxes: List[np.ndarray],
    y_pred_scores: List[float],
    iou_threshold: float = 0.5,
) -> Tuple[float, float, float]:
    """
    Single-class precision, recall, accuracy over a dataset where each image
    has at most one ground-truth car and at most one prediction.
    """
    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for gt_box, gt_label, pred_box, pred_score in zip(
        y_true_boxes, y_true_labels, y_pred_boxes, y_pred_scores
    ):
        has_gt = gt_label == 1
        has_pred = pred_score >= 0.5

        if has_gt and has_pred:
            iou = compute_iou(gt_box, pred_box)
            if iou >= iou_threshold:
                tp += 1
            else:
                fp += 1
                fn += 1
        elif has_gt and not has_pred:
            fn += 1
        elif not has_gt and has_pred:
            fp += 1
        else:
            tn += 1

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return accuracy, precision, recall


def compute_ap(
    y_true_boxes: List[np.ndarray],
    y_true_labels: List[int],
    y_pred_boxes: List[np.ndarray],
    y_pred_scores: List[float],
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute Average Precision (AP) at a fixed IoU threshold (mAP@0.5 for single class).
    Treat each image as at most 1 GT and 1 prediction.
    """
    # sort by prediction score descending
    idxs = np.argsort(-np.array(y_pred_scores))

    tp = []
    fp = []
    num_gt = sum(1 for l in y_true_labels if l == 1)

    for i in idxs:
        gt_box = y_true_boxes[i]
        gt_label = y_true_labels[i]
        pred_box = y_pred_boxes[i]
        score = y_pred_scores[i]

        if score < 0.0:  # filter invalid predictions if any
            continue

        if gt_label == 1:
            iou = compute_iou(gt_box, pred_box)
            if iou >= iou_threshold:
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)
        else:
            tp.append(0)
            fp.append(1)

    if num_gt == 0:
        return 0.0

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)

    recall = tp / (num_gt + 1e-8)
    precision = tp / (tp + fp + 1e-8)

    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precision[recall >= t].max() if np.any(recall >= t) else 0.0
        ap += p / 11.0

    return ap



