from flask import Flask, render_template, request, jsonify, url_for
import os
import uuid
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

MODEL_PATH = "deepfake_model.h5"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("deepfake_model.h5 not found")

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded")

# In Keras flow_from_directory (alphabetical), fake=0 and real=1.
# Default threshold is set to 0.53 (balanced on sample evaluation); override via env var if needed.
THRESHOLD = float(os.environ.get("PREDICTION_THRESHOLD", "0.53"))


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html", threshold=THRESHOLD)


def preprocess_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize((224, 224))
        arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No filename provided"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Upload PNG, JPG, JPEG, WEBP, or BMP."}), 400

    safe_name = secure_filename(file.filename)
    ext = safe_name.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    try:
        x = preprocess_image(path)
    except (UnidentifiedImageError, OSError):
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"error": "Invalid or corrupted image file"}), 400

    pred = float(model.predict(x, verbose=0)[0][0])
    print(f"Raw prediction: {pred:.4f}")

    label = "Real" if pred >= THRESHOLD else "Fake"
    confidence = pred if label == "Real" else 1.0 - pred
    image_url = url_for("static", filename=f"uploads/{filename}")

    return jsonify({
        "result": label,
        "confidence": round(confidence, 4),
        "raw_prediction": round(pred, 4),
        "threshold": THRESHOLD,
        "image_url": image_url,
    })


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum size is 16 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
