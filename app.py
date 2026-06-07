from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import io
from PIL import Image
import uvicorn
import os
import threading
import time

#App Setup 
app = FastAPI(
    title       = "SafeBite Detection API",
    description = "YOLOv8 Kitchen Hygiene Object Detection + Live Webcam",
    version     = "1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

#Load Model
MODEL_PATH = "safebite_best.pt"
model      = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
        print(f"   Classes: {list(model.names.values())}")
    else:
        print(f" Model not found at {MODEL_PATH}")

load_model()

# Colour map per class 
np.random.seed(42)
COLORS = {}
if model:
    COLORS = {
        i: tuple(int(c) for c in np.random.randint(80, 255, 3))
        for i in range(len(model.names))
    }

def image_to_base64(img_array):
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    buffer  = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def draw_boxes(frame, results, conf_threshold=0.4):
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls   = int(box.cls[0])
            conf  = float(box.conf[0])
            label = f"{model.names[cls]} {conf:.2f}"
            color = COLORS.get(cls, (0, 255, 0))

          
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

            
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame

# Webcam Stream Generator 
def webcam_stream(conf=0.4, camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)

    if not cap.isOpened():
        print(" Cannot open webcam")
        return

    frame_count = 0
    start_time  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        results = model.predict(
            source  = frame,
            imgsz   = 640,
            conf    = conf,
            iou     = 0.45,
            verbose = False
        )

        annotated   = draw_boxes(frame.copy(), results)
        total_det   = sum(len(r.boxes) for r in results)

        elapsed = time.time() - start_time
        fps     = frame_count / elapsed if elapsed > 0 else 0

        cv2.putText(annotated, f"FPS: {fps:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Detections: {total_det}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
        cv2.putText(annotated, "SafeBite AI",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    cap.release()

# Routes

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SafeBite Detection API</title>
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                font-family: 'Segoe UI', sans-serif;
                background: #0f1117; color: #e0e0e0;
                min-height: 100vh;
            }
            header {
                background: linear-gradient(135deg, #1a1f2e, #2d3561);
                padding: 20px 40px;
                border-bottom: 2px solid #00ff88;
            }
            header h1 { color: #00ff88; font-size: 28px; }
            header p  { color: #aaa; margin-top: 5px; }
            .container { max-width: 1000px; margin: 30px auto; padding: 0 20px; }
            .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px; }
            .card {
                background: #1a1f2e; border-radius: 12px;
                padding: 20px; border: 1px solid #2d3561;
            }
            .card h3 { color: #00ff88; margin-bottom: 15px; font-size: 16px; }
            .endpoint {
                background: #0f1117; padding: 8px 12px;
                border-radius: 6px; margin: 8px 0;
                font-family: monospace; font-size: 13px;
                border-left: 3px solid #00ff88;
            }
            .method { color: #00b4d8; margin-right: 10px; font-weight: bold; }
            .webcam-section {
                background: #1a1f2e; border-radius: 12px;
                padding: 25px; border: 1px solid #2d3561;
                text-align: center; margin-bottom: 20px;
            }
            .webcam-section h3 { color: #00ff88; margin-bottom: 15px; }
            #webcam-feed {
                width: 640px; height: 480px;
                border: 2px solid #00ff88;
                border-radius: 8px; background: #000;
                max-width: 100%;
            }
            .btn {
                background: #00ff88; color: #000;
                border: none; padding: 10px 25px;
                border-radius: 8px; cursor: pointer;
                font-weight: bold; font-size: 14px;
                margin: 10px 5px 0;
            }
            .btn:hover   { background: #00cc6a; }
            .btn.stop    { background: #ff4444; color: white; }
            .btn.stop:hover { background: #cc0000; }
            .upload-section {
                background: #1a1f2e; border-radius: 12px;
                padding: 25px; border: 1px solid #2d3561;
                margin-bottom: 20px;
            }
            .upload-section h3 { color: #00ff88; margin-bottom: 15px; }
            #result-img {
                max-width: 100%; border-radius: 8px;
                border: 2px solid #2d3561; margin-top: 15px;
                display: none;
            }
            #detections {
                background: #0f1117; padding: 15px;
                border-radius: 8px; margin-top: 15px;
                font-family: monospace; font-size: 13px;
                display: none;
            }
            .det-item {
                padding: 6px 0; border-bottom: 1px solid #2d3561;
                display: flex; justify-content: space-between;
            }
            .conf { color: #00ff88; }
            input[type=file] {
                background: #0f1117; color: #e0e0e0;
                border: 1px solid #2d3561; padding: 8px;
                border-radius: 6px; width: 100%;
            }
            .status { color: #aaa; font-size: 13px; margin-top: 10px; }
        </style>
    </head>
    <body>
        <header>
            <h1> SafeBite Detection API</h1>
            <p>YOLOv8 Kitchen Hygiene Object Detection — Live Webcam + Image Upload</p>
        </header>

        <div class="container">

            <!-- Webcam Section -->
            <div class="webcam-section">
                <h3> Live Webcam Detection</h3>
                <img id="webcam-feed" src="" alt="Webcam feed will appear here"/>
                <br>
                <button class="btn" onclick="startWebcam()">▶ Start Webcam</button>
                <button class="btn stop" onclick="stopWebcam()">⏹ Stop</button>
                <p class="status" id="webcam-status">Click Start to begin live detection</p>
            </div>

            <!-- Upload Section -->
            <div class="upload-section">
                <h3> Image Upload Detection</h3>
                <input type="file" id="image-input" accept="image/*" onchange="detectImage()"/>
                <img id="result-img" src="" alt="Result"/>
                <div id="detections"></div>
            </div>

            <!-- Endpoints -->
            <div class="grid">
                <div class="card">
                    <h3> API Endpoints</h3>
                    <div class="endpoint"><span class="method">POST</span>/detect — Upload image</div>
                    <div class="endpoint"><span class="method">GET</span>/webcam — Live stream</div>
                    <div class="endpoint"><span class="method">GET</span>/health — Status</div>
                    <div class="endpoint"><span class="method">GET</span>/classes — All classes</div>
                    <div class="endpoint"><span class="method">GET</span>/docs — Swagger UI</div>
                </div>
                <div class="card">
                    <h3> Quick Links</h3>
                    <div class="endpoint"><a href="/docs" style="color:#00b4d8">/docs — Interactive API</a></div>
                    <div class="endpoint"><a href="/health" style="color:#00b4d8">/health — Check status</a></div>
                    <div class="endpoint"><a href="/classes" style="color:#00b4d8">/classes — Class list</a></div>
                    <div class="endpoint"><a href="/webcam" style="color:#00b4d8">/webcam — Raw stream</a></div>
                </div>
            </div>
        </div>

        <script>
            let webcamActive = false;

            function startWebcam() {
                webcamActive = true;
                const feed = document.getElementById('webcam-feed');
                feed.src = '/webcam?conf=0.4&t=' + Date.now();
                document.getElementById('webcam-status').textContent = ' Live detection running...';
            }

            function stopWebcam() {
                webcamActive = false;
                const feed = document.getElementById('webcam-feed');
                feed.src = '';
                document.getElementById('webcam-status').textContent = '⏹ Webcam stopped';
            }

            async function detectImage() {
                const input   = document.getElementById('image-input');
                const file    = input.files[0];
                if (!file) return;

                const formData = new FormData();
                formData.append('file', file);

                document.getElementById('detections').style.display = 'block';
                document.getElementById('detections').innerHTML = ' Detecting...';

                const resp = await fetch('/detect?confidence=0.5', {
                    method: 'POST', body: formData
                });
                const data = await resp.json();

                // Show annotated image
                const img  = document.getElementById('result-img');
                img.src    = data.annotated_image;
                img.style.display = 'block';

                // Show detections
                let html = `<b>Found ${data.total_detections} object(s):</b><br><br>`;
                data.detections.forEach(d => {
                    html += `<div class="det-item">
                        <span>${d.class}</span>
                        <span class="conf">${(d.confidence * 100).toFixed(1)}%</span>
                    </div>`;
                });
                document.getElementById('detections').innerHTML = html;
            }
        </script>
    </body>
    </html>
    """

@app.get("/health")
async def health():
    return {
        "status" : " running",
        "model"  : "loaded" if model else "not loaded",
        "classes": list(model.names.values()) if model else []
    }

@app.get("/classes")
async def get_classes():
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"classes": model.names, "count": len(model.names)}

@app.get("/webcam")
async def webcam_feed(conf: float = 0.4, camera: int = 0):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return StreamingResponse(
        webcam_stream(conf=conf, camera_index=camera),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.post("/detect")
async def detect(file: UploadFile = File(...), confidence: float = 0.5):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    try:
        contents = await file.read()
        np_arr   = np.frombuffer(contents, np.uint8)
        img      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not read image")

        results    = model.predict(source=img, conf=confidence, verbose=False)
        result     = results[0]
        detections = []

        for box in result.boxes:
            detections.append({
                "class"     : result.names[int(box.cls)],
                "confidence": round(float(box.conf), 4),
                "bbox"      : {
                    "x1": round(float(box.xyxy[0][0]), 2),
                    "y1": round(float(box.xyxy[0][1]), 2),
                    "x2": round(float(box.xyxy[0][2]), 2),
                    "y2": round(float(box.xyxy[0][3]), 2)
                }
            })

        annotated_b64 = image_to_base64(result.plot())

        return JSONResponse({
            "success"         : True,
            "filename"        : file.filename,
            "total_detections": len(detections),
            "detections"      : detections,
            "annotated_image" : f"data:image/jpeg;base64,{annotated_b64}"
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)