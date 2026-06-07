---
title: SafeBite Detection API
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# SafeBite — Kitchen Hygiene Detection API

SafeBite is a real-time kitchen hygiene monitoring system built on YOLOv8. It detects whether kitchen staff are wearing proper protective equipment and flags pest presence — cockroaches, rats, and lizards — using a single unified object detection model served through a FastAPI backend.

The model was trained on two merged Roboflow datasets and achieves a mAP@50 of 0.861 across 12 detection classes.

---

## Model Performance

The model used in this API is safebite_v3, trained with YOLOv8s for 40 epochs on a merged dataset of kitchen hygiene images.

| Metric | Score |
|---|---|
| mAP@50 | 0.861 |
| mAP@50-95 | 0.523 |
| Precision | 0.859 |
| Recall | 0.795 |
| Model size | 22.5 MB |
| Inference speed | ~3.4ms per image |

---

## What the Model Detects

The model covers three categories across 12 classes.

**PPE compliance** — detecting equipment that is being worn correctly:
apron, gloves, hairnet, mask

**PPE violations** — detecting when required equipment is missing or worn incorrectly:
no_apron, no_gloves, no_hairnet, no_mask, incorrect_mask

**Pest detection** — flagging pest presence near food preparation areas:
cockroach, rat, lizard

Per-class AP@50 scores range from 0.777 (mask) to 0.955 (apron). Pest classes score between 0.815 and 0.875.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Web dashboard with live webcam detection and image upload |
| POST | /detect | Upload an image and receive detection results |
| GET | /webcam | Live MJPEG webcam stream with bounding boxes |
| GET | /health | Returns API status and model information |
| GET | /classes | Returns the list of all detectable class names |
| GET | /docs | Auto-generated Swagger UI for interactive testing |

---

## Usage

The simplest way to test the API is through the /docs endpoint, which provides an interactive interface to upload images and view results directly in the browser.

To use the API programmatically:

```python
import requests

url = "https://YOUR_USERNAME-safebite-detection.hf.space/detect"

with open("kitchen_photo.jpg", "rb") as image:
    response = requests.post(
        url,
        files={"file": image},
        params={"confidence": 0.5}
    )

data = response.json()

print(f"Detections found: {data['total_detections']}")
for item in data["detections"]:
    print(f"  {item['class']}  {item['confidence']:.2f}")
```

The confidence parameter accepts a float between 0.0 and 1.0. The default is 0.5. Lower values return more detections with less certainty; higher values return fewer but more confident results.

---

## Response Format

```json
{
  "success": true,
  "filename": "kitchen.jpg",
  "total_detections": 2,
  "detections": [
    {
      "class": "no_gloves",
      "confidence": 0.914,
      "bbox": {
        "x1": 120.5,
        "y1": 80.2,
        "x2": 340.1,
        "y2": 290.7
      }
    },
    {
      "class": "cockroach",
      "confidence": 0.873,
      "bbox": {
        "x1": 45.2,
        "y1": 310.5,
        "x2": 98.7,
        "y2": 356.2
      }
    }
  ],
  "annotated_image": "data:image/jpeg;base64,..."
}
```

The annotated_image field contains the original image with bounding boxes drawn, returned as a base64-encoded JPEG string. You can display it directly in an HTML img tag or decode it to save as a file.

---

## Parameters

**POST /detect**
- `file` — the image to run detection on (JPG or PNG)
- `confidence` — minimum confidence threshold, default 0.5

**GET /webcam**
- `conf` — confidence threshold, default 0.4
- `camera` — camera device index, default 0

---

## Tech Stack

The model is YOLOv8s from Ultralytics, trained on Google Colab using a T4 GPU. The backend is FastAPI served with Uvicorn. Webcam capture and frame encoding are handled with OpenCV. The application is containerized with Docker for deployment on Hugging Face Spaces.

Datasets were sourced from Roboflow in YOLOv8 format, merged with class index remapping, and augmented during training with standard mosaic, flip, and HSV transforms.

---

## Available Exports

In addition to the PyTorch weights used in this API, the following export formats are available on request:

- ONNX (45.0 MB) — for deployment outside Python environments
- TFLite float32 (44.8 MB) — for Android or edge devices requiring full precision
- TFLite float16 (22.4 MB) — for mobile deployment where size matters

---

## Limitations

The model performs best on images taken in standard kitchen lighting. Detection accuracy may drop in low-light conditions or when objects are partially occluded. The mask and no_gloves classes have the lowest individual scores (0.777 and 0.799 respectively) and may produce more false negatives than other classes.

Webcam detection is available when running the API locally. The hosted version on Hugging Face Spaces does not have access to a physical camera, so the /webcam endpoint is only available in local deployments.