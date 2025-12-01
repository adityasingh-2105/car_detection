import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_car_detector(input_shape=(128, 128, 3)) -> keras.Model:
    """
    Basic CNN for car detection:
      - classification head: predicts presence of car (sigmoid)
      - regression head: predicts bbox [x_c, y_c, w, h] (normalized)
    """
    inputs = keras.Input(shape=input_shape)

    # Simplified: 3 conv layers instead of 4
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)  # Reduced from 256
    x = layers.Dropout(0.2)(x)  # Reduced dropout

    cls_out = layers.Dense(1, activation="sigmoid", name="cls_out")(x)
    bbox_out = layers.Dense(4, activation="sigmoid", name="bbox_out")(x)

    model = keras.Model(inputs=inputs, outputs=[bbox_out, cls_out], name="car_detector")
    return model


def detection_loss(y_true, y_pred_bbox, y_pred_cls):
    """
    y_true: [batch, 5] -> [x_c, y_c, w, h, has_obj]
    """
    bbox_true = y_true[:, :4]
    obj_true = y_true[:, 4:5]

    # classification loss (binary cross-entropy)
    bce = keras.losses.binary_crossentropy(obj_true, y_pred_cls)

    # bbox loss (L1, only when object exists)
    l1 = tf.reduce_sum(tf.abs(bbox_true - y_pred_bbox), axis=-1, keepdims=True)
    l1 = l1 * obj_true  # mask by presence

    bbox_loss = tf.reduce_mean(l1)
    cls_loss = tf.reduce_mean(bce)

    total = cls_loss + bbox_loss
    return total, bbox_loss, cls_loss



