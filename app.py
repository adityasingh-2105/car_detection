import os

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from preprocessing import full_preprocess, resize_and_crop


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        st.warning(f"Model file not found at {model_path}. Train the model first.")
        return None
    model = tf.keras.models.load_model(model_path, compile=False)
    return model


def draw_bbox_on_image(img_bgr: np.ndarray, bbox: np.ndarray, color=(0, 255, 0)) -> np.ndarray:
    """
    bbox is [x_c, y_c, w, h] normalized.
    """
    h, w = img_bgr.shape[:2]
    x_c, y_c, bw, bh = bbox
    if bw <= 0 or bh <= 0:
        return img_bgr

    x1 = int((x_c - bw / 2) * w)
    y1 = int((y_c - bh / 2) * h)
    x2 = int((x_c + bw / 2) * w)
    y2 = int((y_c + bh / 2) * h)

    img_draw = img_bgr.copy()
    cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)
    return img_draw


def main():
    st.title("Car Detection with Custom Deep Learning Model")
    st.write(
        "Upload an image, see the preprocessing pipeline applied, "
        "and view the final car detection with bounding box."
    )

    # sidebar options
    img_size = st.sidebar.slider("Image size", min_value=128, max_value=512, value=128, step=64)
    use_hist_eq = st.sidebar.checkbox("Use histogram equalization", value=False)
    gaussian_kernel = st.sidebar.selectbox("Gaussian kernel size", [0, 3, 5, 7], index=2)
    median_kernel = st.sidebar.selectbox("Median kernel size", [0, 3, 5, 7], index=2)

    model_path = os.path.join("outputs", "car_detector.keras")
    model = load_model(model_path)
    model_input_size = None
    if model is not None and model.input_shape is not None:
        # input shape: (None, H, W, C)
        model_input_size = model.input_shape[1] or img_size
        if img_size != model_input_size:
            st.info(
                f"Model expects {model_input_size}px inputs; overriding slider value ({img_size}px) "
                "for preprocessing and inference."
            )
    effective_size = model_input_size or img_size

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        st.info("Please upload an image to begin.")
        return

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not read the uploaded image.")
        return

    st.subheader("Original Image")
    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), channels="RGB")

    # dummy bbox (centered, full image) to run preprocessing; model will update bbox
    dummy_bbox = np.array([0.5, 0.5, 1.0, 1.0], dtype="float32")

    img_norm, bbox_proc, img_vis = full_preprocess(
        img_bgr,
        dummy_bbox,
        img_size=effective_size,
        use_hist_eq=use_hist_eq,
        gaussian_kernel=gaussian_kernel,
        median_kernel=median_kernel,
        augment=False,
    )

    st.subheader("Preprocessed Image (Shown as RGB)")
    st.image(cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB), channels="RGB")

    if model is None:
        st.warning("Model not loaded, skipping detection.")
        return

    # run prediction
    inp = np.expand_dims(img_norm, axis=0)
    pred_bbox, pred_cls = model.predict(inp, verbose=0)
    pred_bbox = pred_bbox[0]
    pred_score = float(pred_cls[0][0])
    detection_threshold = 0.5
    is_detected = pred_score >= detection_threshold

    st.subheader("Detection Result")
    st.write(f"**Car probability:** {pred_score:.3f}")
    if is_detected:
        st.success("Car detected ✅")
    else:
        st.warning("No car detected ❌")

    # draw bbox on a resized copy of original image (for nicer view)
    resized_for_draw = resize_and_crop(img_bgr, effective_size)
    img_with_box = draw_bbox_on_image(resized_for_draw, pred_bbox) if is_detected else resized_for_draw
    st.image(cv2.cvtColor(img_with_box, cv2.COLOR_BGR2RGB), channels="RGB")


if __name__ == "__main__":
    main()



