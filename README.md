# Deepfake Image Detector

A Flask web application that classifies uploaded images as **Real** or **Fake** using a fine-tuned TensorFlow/Keras `EfficientNetB0` model (`deepfake_model.h5`).

## Project Structure

```text
.
├── app.py                # Flask web server & prediction API
├── train_model.py        # EfficientNetB0 training script
├── utils.py              # OpenCV Haar-cascade face cropping helpers
├── deepfake_model.h5     # Pretrained Keras model (~33.7 MB)
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Web UI for uploading and analyzing images
└── static/
    └── uploads/          # Temporary uploaded images (git-ignored)
```

## Setup

Use **Python 3.10–3.12** (TensorFlow does not support all newer Python releases such as 3.14 yet):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the App

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser, upload an image (`PNG`, `JPG`, `JPEG`, `WEBP`, or `BMP`, max 16 MB), and click **Analyze Image**.

You can override the classification threshold (default `0.53`) via an environment variable:

```bash
# PowerShell
$env:PREDICTION_THRESHOLD="0.55"
python app.py
```

### API Endpoint

`POST /upload` (multipart form-data with field `image`):

```json
{
  "result": "Real",
  "confidence": 0.5475,
  "raw_prediction": 0.5475,
  "threshold": 0.53,
  "image_url": "/static/uploads/<uuid>.jpg"
}
```

## Training

`train_model.py` expects the following directory layout:

```text
dataset/
├── train/
│   ├── fake/
│   └── real/
└── val/
    ├── fake/
    └── real/
```

Run training with:

```bash
python train_model.py --dataset dataset --epochs 30 --batch_size 16 --img_size 224
```

## Notes & Limitations

- The included `deepfake_model.h5` was trained with `rescale=1.0/255` inputs on top of Keras `EfficientNetB0` (which already contains built-in rescaling/normalization layers), so raw sigmoid outputs cluster narrowly around `0.42–0.64`.
- On a 100 real / 100 fake sample check from the local training set, a threshold of `0.53` achieved balanced accuracy around `67.5%` (`70/100` real, `65/100` fake), whereas `0.58` skewed heavily toward `Fake` (`16/100` real, `98/100` fake).
- For higher accuracy, retrain with a balanced dataset that includes both `train/` and `val/` splits and matches EfficientNet's expected input preprocessing.
