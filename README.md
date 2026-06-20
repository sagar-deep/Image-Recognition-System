# Image-Recognition-System

A full-stack web application that detects multiple objects in an uploaded image
using the **YOLO11** deep learning model (Ultralytics), draws bounding boxes
and confidence scores with **OpenCV**, and serves everything through a
**Flask** backend with a modern, responsive, dark-themed UI.

The application supports image upload, real-time object detection,
confidence-based predictions, detection history tracking, and visualized
results through an intuitive web interface.


---

## Features

| # | Feature | Status |
|---|---------|--------|
| 1 | Upload images through a web interface | Drag-and-drop + file picker |
| 2 | Detect multiple objects in a single image | YOLO11 multi-object detection |
| 3 | Draw bounding boxes around detected objects | OpenCV rectangle overlay |
| 4 | Display object labels | Per-box label + table |
| 5 | Display confidence scores | Percentage on box + progress bar |
| 6 | Show total detected object count | Summary cards |
| 7 | Save uploaded images | `static/uploads/` |
| 8 | Save processed images with detection results | `static/results/` |
| 9 | Detection history page | `/history` with thumbnails & stats |
| 10 | Modern responsive dark-themed UI | Custom "machine vision HUD" theme |
| 11 | Complete project structure + setup instructions | This document |

---

## Tech Stack

- **Python 3.10+**
- **Flask** — web server, routing, templating
- **Ultralytics YOLO11** — state-of-the-art object detection model
- **OpenCV (cv2)** — image reading, bounding-box drawing, saving
- **TensorFlow / Keras** — Deep learning framework support
- **HTML / CSS / JavaScript** — frontend (vanilla, no framework required)

---

## Project Structure

```
## Project Structure

Image-Recognition-System/
│
├── app.py
├── requirements.txt
├── README.md
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   ├── history.html
│   └── 404.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── upload.js
│   │   └── main.js
│   ├── uploads/
│   └── results/
│
└── history/
    └── detection_history.json
```

---

## Setup Instructions

### 1. Clone / copy the project
Place the `Image-Recognition-System` folder anywhere on your machine.

### 2. Create a virtual environment (recommended)
```bash
cd Image-Recognition-System
python3 -m venv venv

# Activate it
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

This installs Flask, Ultralytics (YOLO11), OpenCV, TensorFlow, and supporting
libraries. The first time you run the app, **Ultralytics will automatically
download the `yolo11l.pt` model weights from the official
Ultralytics release assets — make sure you have an internet connection for
this one-time download.

> **Want higher accuracy instead of speed?** Open `app.py` and change:
> ```python
> MODEL_PATH = 'yolo11l.pt'   # large — higher accuracy object detection
> ```
> to `yolo11s.pt` (small), `yolo11m.pt` (medium), `yolo11l.pt` (large), or
> `yolo11x.pt` (extra-large) for progressively higher accuracy at the cost
> of speed. All download automatically on first use.

### 4. Run the app
```bash
python app.py
```

You should see:
```
[INFO] Loading YOLO11 model from 'yolo11l.pt' ...
[INFO] YOLO11 model loaded successfully.
 * Running on http://127.0.0.1:5000
```

### 5. Open in your browser
Navigate to **http://127.0.0.1:5000**

---

## Using the App

1. **Detect page (`/`)** — Drag an image into the dropzone or click to
   browse. Click **Run Object Detection**.
2. The backend saves your original image to `static/uploads/`, runs YOLO11
   inference, draws bounding boxes + labels + confidence scores with OpenCV,
   and saves the annotated image to `static/results/`.
3. **Results page** — View the original vs. processed image side-by-side,
   a summary of total objects / unique classes / average confidence /
   inference time, and a full table of every detection with its bounding
   box coordinates.
4. **History page (`/history`)** — Browse every past detection run as a
   thumbnail grid. Click any card to revisit its full results. Use
   **Clear History** to wipe the log (saved image files are kept on disk).

---

## API Endpoint

`GET /api/detections` returns the full detection history as JSON — useful
if you want to extend the project with a separate frontend or mobile app.

---

## How Detection Works (Code Walkthrough)

The core logic lives in `app.py` inside the `run_detection()` function:

1. **Read image** — `cv2.imread()` loads the uploaded file as a NumPy array.
2. **Run inference** — `model.predict(source=image, conf=0.60)` runs the
   YOLO11 model; `conf=0.60` filters out low-confidence guesses.
3. **Parse results** — for each detected box, extract `(x1, y1, x2, y2)`
   pixel coordinates, the predicted `class_id`, and `confidence` score.
4. **Draw with OpenCV** — `cv2.rectangle()` draws the bounding box,
   `cv2.putText()` renders the label + confidence percentage, with a
   filled background rectangle behind the text for readability. Each
   object class gets a consistent, distinct color.
5. **Save & log** — the annotated image is written to `static/results/`,
   and a record (filenames, detections, timestamp, inference time) is
   appended to `history/detection_history.json`.

---

## Notes on TensorFlow / Keras
TensorFlow and Keras are included as part of the machine learning stack and can be used for image preprocessing, feature extraction, and integration with custom deep learning workflows.

---

## Possible Extensions (ideas for going further)

- User authentication and personalized detection history
- Batch image processing
- Real-time webcam object detection
- Database integration (SQLite/PostgreSQL)
- Advanced search and filtering for detection history
- Cloud deployment and scalability improvements

---

## Production Notes

- The built-in Flask server (`app.run()`) is for **development only**. For
  production, use a WSGI server such as **Gunicorn**:
  ```bash
  gunicorn -w 4 -b 0.0.0.0:8000 app:app
  ```
- Change `app.config['SECRET_KEY']` to a secure, random value.
- Set `debug=False` in `app.run()` before deploying.

---

## License

This project may be modified, distributed, and reused for educational, research, and development purposes.