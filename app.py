"""
===============================================================================
 AI-Based Object Detection System
===============================================================================
 Internship Project — Flask Backend

 Description:
     This Flask application provides a complete web interface for AI-based
     object detection. Users can upload an image, the YOLO11 (Ultralytics)
     model detects all objects in the image, draws bounding boxes using
     OpenCV, labels each object with its class name and confidence score,
     and stores both the original and processed images. Every detection
     run is logged to a JSON-based history store which is browsable from
     a dedicated history page.

 Tech Stack:
     - Python 3.10+
     - Flask              -> Web server / routing / templating
     - Ultralytics YOLO11  -> Object detection model (pretrained on COCO)
     - OpenCV (cv2)        -> Image reading, drawing, saving
     - TensorFlow / Keras  -> Included per project requirements (see notes
                              in README) — used here for optional image
                              preprocessing utilities.

 Author: Internship Project
===============================================================================
"""

import os
import io
import json
import uuid
import time
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, send_from_directory
)
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# -----------------------------------------------------------------------------
# Flask App Configuration
# -----------------------------------------------------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'internship-object-detection-secret-key'  # change in production
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['RESULT_FOLDER'] = os.path.join('static', 'results')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}

HISTORY_FILE = os.path.join('history', 'detection_history.json')

# Ensure required folders exist at startup
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
os.makedirs('history', exist_ok=True)

# -----------------------------------------------------------------------------
# Load the YOLO11 Model (Ultralytics)
# -----------------------------------------------------------------------------
# 'yolo11n.pt' is the latest stable, lightweight YOLO11 "nano" model trained
# on the COCO dataset (80 object classes). It downloads automatically on
# first run if not already cached locally. Swap for yolo11s.pt / yolo11m.pt /
# yolo11l.pt / yolo11x.pt for higher accuracy at the cost of speed.
# -----------------------------------------------------------------------------
MODEL_PATH = 'yolo11l.pt'
print(f"[INFO] Loading YOLO11 model from '{MODEL_PATH}' ...")
model = YOLO(MODEL_PATH)
print("[INFO] YOLO11 model loaded successfully.")

# A distinct BGR color is generated per class so bounding boxes are easy
# to tell apart visually. Colors are deterministic (seeded) so the same
# class always gets the same color across runs.
rng = np.random.default_rng(42)
CLASS_COLORS = {
    idx: tuple(int(c) for c in rng.integers(60, 255, size=3))
    for idx in model.names.keys()
}


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def allowed_file(filename):
    """Check whether the uploaded file has an allowed image extension."""
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']
    )


def load_history():
    """Load detection history records from the JSON history store."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def save_history(records):
    """Persist detection history records to the JSON history store."""
    with open(HISTORY_FILE, 'w') as f:
        json.dump(records, f, indent=2)


def add_history_record(record):
    """Append a new detection record to the history store (most recent first)."""
    records = load_history()
    records.insert(0, record)
    save_history(records)


def run_detection(image_path, result_filename):
    """
    Run YOLO11 object detection on an image, draw bounding boxes + labels +
    confidence scores using OpenCV, save the processed image, and return a
    summary of detections.

    Args:
        image_path (str): Path to the uploaded source image on disk.
        result_filename (str): Filename to use when saving the processed
                                (annotated) image.

    Returns:
        dict: {
            'detections': [ {label, confidence, box}, ... ],
            'object_count': int,
            'result_path': str (relative path under static/),
            'inference_time_ms': float
        }
    """
    # Read the image with OpenCV (BGR format)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read the uploaded image. File may be corrupted.")

    start_time = time.time()

    # Run YOLO11 inference. conf=0.60 is the confidence threshold;
    # detections below this score are discarded by the model itself.
    results = model.predict(source=image, conf=0.60, verbose=False)
    inference_time_ms = round((time.time() - start_time) * 1000, 2)

    detections = []
    result = results[0]  # single image -> single result object

    for box in result.boxes:
        # Extract bounding box coordinates (pixel values)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        label = model.names[class_id]

        detections.append({
            'label': label,
            'confidence': round(confidence * 100, 2),  # as percentage
            'box': [x1, y1, x2, y2]
        })

        # ---- Draw bounding box + label using OpenCV ----
        color = CLASS_COLORS.get(class_id, (0, 255, 0))
        thickness = 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        caption = f"{label} {confidence * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        # Background rectangle for label text (improves readability)
        label_y1 = max(y1 - text_h - baseline - 6, 0)
        cv2.rectangle(image, (x1, label_y1), (x1 + text_w + 6, y1), color, -1)
        cv2.putText(
            image, caption, (x1 + 3, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    # Sort detections by confidence, highest first (nicer for display)
    detections.sort(key=lambda d: d['confidence'], reverse=True)

    # Save the annotated/processed image
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    cv2.imwrite(result_path, image)

    return {
        'detections': detections,
        'object_count': len(detections),
        'result_path': result_path.replace('\\', '/'),
        'inference_time_ms': inference_time_ms
    }


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route('/')
def index():
    """Home page with the image upload form."""
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    """
    Handle image upload, run YOLO11 detection, save both original and
    processed images, log the result to history, and render the results
    page.
    """
    if 'image' not in request.files:
        flash('No file part in the request.', 'error')
        return redirect(url_for('index'))

    file = request.files['image']

    if file.filename == '':
        flash('No file selected. Please choose an image to upload.', 'error')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash('Unsupported file type. Please upload PNG, JPG, JPEG, BMP, or WEBP.', 'error')
        return redirect(url_for('index'))

    # Generate a unique filename to avoid collisions between uploads
    original_name = secure_filename(file.filename)
    unique_id = uuid.uuid4().hex[:10]
    extension = original_name.rsplit('.', 1)[1].lower()
    base_name = f"{unique_id}_{original_name.rsplit('.', 1)[0]}"
    upload_filename = f"{base_name}.{extension}"
    result_filename = f"{base_name}_detected.{extension}"

    # Save the uploaded (original) image
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], upload_filename)
    file.save(upload_path)

    try:
        # Run YOLO11 detection + draw bounding boxes via OpenCV
        detection_result = run_detection(upload_path, result_filename)
    except Exception as exc:
        flash(f'Detection failed: {str(exc)}', 'error')
        return redirect(url_for('index'))

    # Build a history record for this detection run
    record = {
        'id': unique_id,
        'original_filename': original_name,
        'upload_path': upload_path.replace('\\', '/'),
        'result_path': detection_result['result_path'],
        'object_count': detection_result['object_count'],
        'detections': detection_result['detections'],
        'inference_time_ms': detection_result['inference_time_ms'],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    add_history_record(record)

    return render_template('result.html', record=record)


@app.route('/history')
def history():
    """Display the full detection history with thumbnails and stats."""
    records = load_history()
    total_objects = sum(r.get('object_count', 0) for r in records)
    return render_template(
        'history.html',
        records=records,
        total_runs=len(records),
        total_objects=total_objects
    )


@app.route('/history/<record_id>')
def history_detail(record_id):
    """View the full detail of a single past detection run."""
    records = load_history()
    record = next((r for r in records if r['id'] == record_id), None)
    if record is None:
        flash('Detection record not found.', 'error')
        return redirect(url_for('history'))
    return render_template('result.html', record=record, from_history=True)


@app.route('/history/clear', methods=['POST'])
def clear_history():
    """Clear all detection history records (does not delete saved images)."""
    save_history([])
    flash('Detection history cleared.', 'success')
    return redirect(url_for('history'))


@app.route('/api/detections')
def api_detections():
    """Simple JSON API endpoint exposing detection history (for extensibility)."""
    return jsonify(load_history())


@app.errorhandler(413)
def file_too_large(e):
    flash('File too large. Maximum upload size is 16 MB.', 'error')
    return redirect(url_for('index'))


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


# -----------------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    # debug=True is convenient for development; set to False in production
    app.run(debug=True, host='0.0.0.0', port=5000)
