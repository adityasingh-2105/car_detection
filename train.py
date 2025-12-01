import argparse
import os

import numpy as np
import tensorflow as tf
import yaml
from tensorflow import keras

from data_loader import build_tf_dataset
from metrics import compute_pr_metrics, compute_ap
from model import build_car_detector, detection_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config)

    data_root = args.data_root or cfg["data_root"]
    img_size = args.img_size or cfg["img_size"]
    batch_size = args.batch_size or cfg["batch_size"]
    epochs = args.epochs or cfg["epochs"]
    output_dir = args.output_dir or cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    train_images = os.path.join(data_root, cfg["train_images_dir"])
    val_images = os.path.join(data_root, cfg["val_images_dir"])
    train_labels = os.path.join(data_root, cfg["train_labels_dir"])
    val_labels = os.path.join(data_root, cfg["val_labels_dir"])

    print(f"Train images: {train_images}")
    print(f"Val images:   {val_images}")

    train_ds = build_tf_dataset(
        train_images,
        train_labels,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        use_hist_eq=cfg.get("use_hist_eq", False),
        gaussian_kernel=cfg.get("gaussian_kernel", 5),
        median_kernel=cfg.get("median_kernel", 5),
    )

    val_ds = build_tf_dataset(
        val_images,
        val_labels,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        use_hist_eq=cfg.get("use_hist_eq", False),
        gaussian_kernel=cfg.get("gaussian_kernel", 5),
        median_kernel=cfg.get("median_kernel", 5),
    )

    model = build_car_detector(input_shape=(img_size, img_size, 3))
    optimizer = keras.optimizers.Adam(learning_rate=cfg["learning_rate"])

    @tf.function
    def train_step(images, targets):
        with tf.GradientTape() as tape:
            pred_bbox, pred_cls = model(images, training=True)
            total_loss, bbox_loss, cls_loss = detection_loss(targets, pred_bbox, pred_cls)
        grads = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return total_loss, bbox_loss, cls_loss

    @tf.function
    def val_step(images, targets):
        pred_bbox, pred_cls = model(images, training=False)
        total_loss, bbox_loss, cls_loss = detection_loss(targets, pred_bbox, pred_cls)
        return total_loss, bbox_loss, cls_loss, pred_bbox, pred_cls

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        # training
        train_losses = []
        for batch, (images, targets) in enumerate(train_ds):
            total_loss, bbox_loss, cls_loss = train_step(images, targets)
            train_losses.append(total_loss.numpy())
            if (batch + 1) % 50 == 0:
                print(
                    f"  Batch {batch+1}: total={total_loss.numpy():.4f}, "
                    f"bbox={bbox_loss.numpy():.4f}, cls={cls_loss.numpy():.4f}"
                )

        # validation
        val_losses = []
        gt_boxes = []
        gt_labels = []
        pred_boxes = []
        pred_scores = []

        for images, targets in val_ds:
            total_loss, bbox_loss, cls_loss, pb, pc = val_step(images, targets)
            val_losses.append(total_loss.numpy())

            # collect metrics
            gt_boxes.extend(targets[:, :4].numpy())
            gt_labels.extend((targets[:, 4] > 0.5).numpy().astype(int))
            pred_boxes.extend(pb.numpy())
            pred_scores.extend(pc.numpy().reshape(-1))

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        acc, prec, rec = compute_pr_metrics(
            list(map(np.array, gt_boxes)),
            list(gt_labels),
            list(map(np.array, pred_boxes)),
            list(pred_scores),
        )
        map_50 = compute_ap(
            list(map(np.array, gt_boxes)),
            list(gt_labels),
            list(map(np.array, pred_boxes)),
            list(pred_scores),
            iou_threshold=0.5,
        )

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, mAP@0.5={map_50:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(output_dir, os.path.basename(cfg["model_path"]))
            os.makedirs(output_dir, exist_ok=True)
            model_path = os.path.abspath(model_path)
            tmp_path = model_path + ".tmp"
            if not (tmp_path.endswith(".keras") or tmp_path.endswith(".h5")):
                tmp_path += ".keras"
            model.save(tmp_path)  # saves in native Keras format
            if os.path.exists(model_path):
                os.remove(model_path)
            os.replace(tmp_path, model_path)
            print(f"  Saved best model to {model_path}")


if __name__ == "__main__":
    main()



