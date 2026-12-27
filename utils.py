import cv2
import os
from PIL import Image
import numpy as np

# Path to OpenCV Haar cascade (cv2 has built-in path)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def extract_largest_face(image_path, save_path=None, size=(224,224)):
    """
    Detect largest face using Haar cascade, crop and resize.
    Returns PIL.Image or None if no face found.
    If save_path provided, file will be saved.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(HAAR_PATH)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30,30))
    if len(faces) == 0:
        # fallback: resize full image
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGB")
        pil = pil.resize(size)
        if save_path:
            pil.save(save_path)
        return pil

    # pick largest face
    faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
    x,y,w,h = faces[0]
    face_img = img[y:y+h, x:x+w]
    pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)).convert("RGB")
    pil = pil.resize(size)
    if save_path:
        pil.save(save_path)
    return pil

def preprocess_for_model(pil_image):
    """Convert PIL to numpy array scaled 0..1 and shape (1, h, w, 3)."""
    arr = np.array(pil_image).astype("float32") / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    arr = np.expand_dims(arr, axis=0)
    return arr
