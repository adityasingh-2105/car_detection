## Car Detection with Custom Deep Learning Model

This project trains a custom deep learning model to **detect cars in images and draw bounding boxes** around them, then serves the model via a **Streamlit** web app.

### Features
- **Full preprocessing pipeline**:
  - Resizing
  - Cropping
  - Grayscale conversion
  - Normalization
  - Noise reduction (Gaussian / median filtering)
  - Optional histogram equalization
  - Data augmentation: rotation, flipping, zooming, brightness adjustments
- **Custom model training** with TensorFlow / Keras
- **Evaluation**: accuracy, precision, recall, and mAP@0.5 (single-class car detection)
- **Streamlit web UI**:
  - Upload image
  - Visualize preprocessing
  - View detection output with bounding boxes

### 1. Dataset Format (your `car_dataset-master` folder)

This repo is wired to the provided `car_dataset-master` dataset with the following layout:

```text
car_dataset-master/
  train/
    images/
      *.jpg
    labels/
      *.txt
  valid/
    images/
      *.jpg
    labels/
      *.txt
  test/
    images/
      *.jpg
    labels/
      *.txt
```

Each label file is YOLO-style with one line per car:

```text
0 x_center y_center width height
```

where all coordinates are **normalized** to \([0, 1]\) relative to image width/height.  
Class `0` is assumed to be **car**.

### 2. Setup

```bash
pip install -r requirements.txt
```

Place your dataset under `data/` as described above.

### 3. Train the Model on `car_dataset-master`

```bash
python train.py
```

This will:
- Build the preprocessing + augmentation pipeline
- Train a simple CNN-based detector (single-car per image)
- Save:
  - Trained model: `outputs/car_detector.keras`
  - Metrics and plots in `outputs/`

### 4. Run the Streamlit App Locally

```bash
streamlit run app.py
```

You can then:
- Upload an image
- See the preprocessed image
- See the predicted bounding box (if any)

### 5. Deploy on Streamlit Cloud

1. Push this project to a Git repository (GitHub / GitLab / Bitbucket).
2. Go to Streamlit Community Cloud and create a new app from your repo.
3. Set:
   - **Main file**: `app.py`
   - **Python version**: 3.10 or compatible with the `requirements.txt`
4. Make sure:
   - `requirements.txt` is in the repo root.
   - Your trained model file (e.g., `outputs/car_detector.keras`) is committed or downloaded from a URL in `app.py`.
5. Deploy; Streamlit will install dependencies and run the app.

### 6. Notes

- The example model is intentionally lightweight and single-class. For multi-class or more robust detection (e.g., multiple cars per image), you can swap in a more advanced architecture (e.g., SSD/YOLO) while reusing the preprocessing and app structure.
- mAP computation is implemented for single-class detection at IoU 0.5 in `metrics.py`.


