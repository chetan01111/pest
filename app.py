# backend/app.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from ultralytics import YOLO

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO11 model
import os
model_path = os.path.join(os.path.dirname(__file__), "models", "pest_model.pt")
model = YOLO(model_path)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        bytes_data = await file.read()
        img = Image.open(io.BytesIO(bytes_data)).convert("RGB")
        # Run inference
        results = model.predict(img, imgsz=640)
        r = results[0]
        boxes = []
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label = r.names[int(box.cls[0])]
            score = float(box.conf[0])
            boxes.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "label": label,
                "score": score
            })
        return {"detections": boxes}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
