from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
import torch.nn as nn
import cv2
import numpy as np
import os
import re
import math
import shutil
from typing import Optional, List
import uuid
from datetime import datetime
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import base64


# ============================================
# MODEL DEFINITIONS (same as training)
# ============================================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential() if in_channels == out_channels and stride == 1 else \
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


class ImprovedYOLOv5(nn.Module):
    def __init__(self, num_classes=4):
        super(ImprovedYOLOv5, self).__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            ResidualBlock(3, 32, stride=2),
            ResidualBlock(32, 64),
            nn.MaxPool2d(2),
            ResidualBlock(64, 128),
            ResidualBlock(128, 256),
            nn.MaxPool2d(2),
            ResidualBlock(256, 512),
            ResidualBlock(512, 1024),
        )
        self.neck = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, (num_classes + 5), kernel_size=1)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.neck(x)
        x = self.head(x)
        batch_size, channels, height, width = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(batch_size, height * width, channels)
        return x, (height, width)


# ============================================
# Non-Maximum Suppression (NMS) Function
# ============================================

def calculate_iou(box1, box2):
    """Calculate IoU between two bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def apply_nms(detections, iou_threshold=0.5):
    """Apply Non-Maximum Suppression to remove overlapping detections."""
    if len(detections) == 0:
        return []

    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    keep = []

    while len(detections) > 0:
        best = detections[0]
        keep.append(best)

        remaining = []
        for det in detections[1:]:
            iou = calculate_iou(best['bbox'], det['bbox'])
            if iou < iou_threshold:
                remaining.append(det)

        detections = remaining

    return keep


# ============================================
# Helper Functions
# ============================================

def extract_boxes(grid_predictions, confidence_threshold=0.3):
    """Convert grid cell predictions to bounding boxes."""
    grid_cells = grid_predictions.size(0)
    grid_size = int(math.sqrt(grid_cells))
    num_classes = grid_predictions.size(1) - 5

    objectness = torch.sigmoid(grid_predictions[:, 4])
    confident_mask = objectness > confidence_threshold

    if not confident_mask.any():
        return []

    confident_indices = confident_mask.nonzero(as_tuple=True)[0]
    grid_y = torch.div(confident_indices, grid_size, rounding_mode='floor')
    grid_x = confident_indices % grid_size
    confident_preds = grid_predictions[confident_indices]

    x_center = (torch.sigmoid(confident_preds[:, 0]) + grid_x) / grid_size
    y_center = (torch.sigmoid(confident_preds[:, 1]) + grid_y) / grid_size
    w = torch.exp(confident_preds[:, 2])
    h = torch.exp(confident_preds[:, 3])

    x1 = torch.clamp(x_center - w / 2, 0, 1)
    y1 = torch.clamp(y_center - h / 2, 0, 1)
    x2 = torch.clamp(x_center + w / 2, 0, 1)
    y2 = torch.clamp(y_center + h / 2, 0, 1)

    class_probs = torch.softmax(confident_preds[:, 5:], dim=1)
    class_ids = torch.argmax(class_probs, dim=1)
    max_class_probs = torch.max(class_probs, dim=1)[0]

    detections = []
    for i in range(len(confident_indices)):
        if w[i] * h[i] > 0:
            detections.append({
                'bbox': [x1[i].item(), y1[i].item(), x2[i].item(), y2[i].item()],
                'confidence': objectness[confident_indices[i]].item(),
                'class_id': class_ids[i].item(),
                'class_prob': max_class_probs[i].item()
            })
    return detections


def predict_disease(model, image_path, device, img_size=416, confidence_threshold=0.25, iou_threshold=0.45):
    """Predict liver disease from image with NMS."""
    image = cv2.imread(image_path)
    if image is None:
        return [], 0, 0

    original_h, original_w = image.shape[:2]
    image_resized = cv2.resize(image, (img_size, img_size))
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    image_normalized = image_rgb.astype(np.float32) / 255.0
    image_transposed = np.transpose(image_normalized, (2, 0, 1))
    image_tensor = torch.tensor(image_transposed).float().unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        predictions, grid_size = model(image_tensor)

    raw_detections = extract_boxes(predictions[0], confidence_threshold)
    raw_detections = apply_nms(raw_detections, iou_threshold)

    class_names = ['healthy', 'fatty_liver', 'cirrhosis', 'hepatitis']
    arabic_names = {
        'healthy': 'سليم',
        'fatty_liver': 'كبد دهني',
        'cirrhosis': 'تليف الكبد',
        'hepatitis': 'التهاب الكبد'
    }
    disease_colors_rgb = {
        'healthy': (0, 255, 0),
        'fatty_liver': (255, 255, 0),
        'cirrhosis': (255, 0, 255),
        'hepatitis': (0, 150, 255)
    }
    disease_colors_bgr = {
        'healthy': (0, 255, 0),
        'fatty_liver': (0, 255, 255),
        'cirrhosis': (255, 0, 255),
        'hepatitis': (255, 150, 0)
    }

    detections = []
    for det in raw_detections:
        x1, y1, x2, y2 = det['bbox']
        class_id = det['class_id']
        confidence = det['confidence'] * det['class_prob']

        x1_img = int(x1 * original_w)
        y1_img = int(y1 * original_h)
        x2_img = int(x2 * original_w)
        y2_img = int(y2 * original_h)

        x1_img = max(0, min(x1_img, original_w - 1))
        y1_img = max(0, min(y1_img, original_h - 1))
        x2_img = max(0, min(x2_img, original_w - 1))
        y2_img = max(0, min(y2_img, original_h - 1))

        if (x2_img - x1_img) < 10 or (y2_img - y1_img) < 10:
            continue

        disease_en = class_names[class_id] if class_id < len(class_names) else 'unknown'
        disease_ar = arabic_names.get(disease_en, disease_en)

        detections.append({
            'disease_en': disease_en,
            'disease_ar': disease_ar,
            'confidence': float(confidence),
            'bbox': [x1_img, y1_img, x2_img, y2_img],
            'color_rgb': disease_colors_rgb.get(disease_en, (255, 255, 255)),
            'color_bgr': disease_colors_bgr.get(disease_en, (255, 255, 255))
        })

    # Sort by confidence (highest first)
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

    return detections, original_h, original_w


def draw_detections_with_highlight(image_path, detections, highlight_idx=None, save_path=None, scale_factor=1.5):
    """Draw bounding boxes with option to highlight a specific detection."""
    image = cv2.imread(image_path)
    if image is None:
        return None

    if scale_factor != 1.0:
        new_w = int(image.shape[1] * scale_factor)
        new_h = int(image.shape[0] * scale_factor)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        scaled_detections = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            scaled_detections.append({
                **det,
                'bbox': [int(x1 * scale_factor), int(y1 * scale_factor),
                         int(x2 * scale_factor), int(y2 * scale_factor)]
            })
        detections = scaled_detections

    thickness = max(2, int(min(image.shape[0], image.shape[1]) / 150))
    font_scale = max(0.5, min(image.shape[0], image.shape[1]) / 400)
    thickness_txt = max(1, int(font_scale))

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det['bbox']
        color = det['color_bgr']
        confidence = det['confidence']
        disease_ar = det['disease_ar']

        # Highlight the selected detection
        is_highlighted = (highlight_idx is not None and i == highlight_idx)
        if is_highlighted:
            # Thicker border and different style for highlighted box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness + 2)
            # Add a semi-transparent overlay
            overlay = image.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
        else:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # Draw number label
        label_num = f"#{i + 1}"
        (num_w, num_h), _ = cv2.getTextSize(label_num, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, thickness_txt)
        cv2.rectangle(image, (x1, y1 - num_h - 8), (x1 + num_w + 8, y1), color, -1)
        cv2.putText(image, label_num, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255),
                    thickness_txt)

        # Draw disease label
        label = f"{disease_ar}: {confidence:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness_txt)

        label_y = y1 - num_h - 12
        if label_y - label_h < 0:
            label_y = y2 + label_h + 5

        cv2.rectangle(image, (x1, label_y - label_h - 5), (x1 + label_w + 10, label_y + 5), color, -1)
        cv2.putText(image, label, (x1 + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness_txt)

    if save_path:
        cv2.imwrite(save_path, image)

    return image


# ============================================
# FastAPI App
# ============================================

app = FastAPI(title="Liver Disease Detection API - YOLOv5")

UPLOAD_DIR = "uploads"
RESULT_DIR = "results"
PLOT_DIR = "plots"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on {device}...")

model = ImprovedYOLOv5(num_classes=4).to(device)

model_path = "models/best_liver_disease_model.pth"
if os.path.exists(model_path):
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f"✅ Model loaded successfully from {model_path}")
else:
    print(f"⚠️ Model not found at {model_path}, using random weights")

model.eval()


@app.get("/", response_class=HTMLResponse)
async def root():
    return get_html_ui()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict liver disease from uploaded image."""
    try:
        file_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file_id}_{file.filename}"
        file_path = os.path.join(UPLOAD_DIR, filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        detections, img_h, img_w = predict_disease(
            model, file_path, device,
            confidence_threshold=0.25,
            iou_threshold=0.45
        )

        # Store detections in a global dict for highlight endpoint
        if not hasattr(app, 'detections_cache'):
            app.detections_cache = {}
        app.detections_cache[file_id] = {
            'file_path': file_path,
            'detections': detections
        }

        # Draw initial annotated image
        annotated_path = os.path.join(RESULT_DIR, f"annotated_{filename}")
        annotated_image = draw_detections_with_highlight(file_path, detections, highlight_idx=None,
                                                         save_path=annotated_path, scale_factor=1.5)

        if annotated_image is not None:
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            _, buffer = cv2.imencode('.jpg', annotated_image, encode_params)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
        else:
            image_base64 = None

        disease_counts = {}
        for det in detections:
            disease = det['disease_en']
            disease_counts[disease] = disease_counts.get(disease, 0) + 1

        # Get top 6 detections by confidence
        top_detections = detections[:6]

        result = {
            "success": True,
            "detections": detections,
            "top_detections": top_detections,
            "image_base64": image_base64,
            "image_width": img_w,
            "image_height": img_h,
            "num_detections": len(detections),
            "disease_counts": disease_counts,
            "file_id": file_id
        }

        if detections:
            disease_detections = [d for d in detections if d['disease_en'] != 'healthy']
            if disease_detections:
                primary = max(disease_detections, key=lambda x: x['confidence'])
            else:
                primary = max(detections, key=lambda x: x['confidence'])

            result["primary_diagnosis"] = {
                "disease_en": primary['disease_en'],
                "disease_ar": primary['disease_ar'],
                "confidence": primary['confidence']
            }
        else:
            result["primary_diagnosis"] = {
                "disease_en": "no_detection",
                "disease_ar": "لم يتم اكتشاف أي منطقة",
                "confidence": 0.0
            }

        return JSONResponse(content=result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )


@app.post("/highlight/{file_id}/{detection_idx}")
async def highlight_detection(file_id: str, detection_idx: int):
    """Get image with a specific detection highlighted."""
    try:
        if not hasattr(app, 'detections_cache') or file_id not in app.detections_cache:
            return JSONResponse(status_code=404, content={"success": False, "error": "Session expired"})

        cache_data = app.detections_cache[file_id]
        file_path = cache_data['file_path']
        detections = cache_data['detections']

        if detection_idx < 0 or detection_idx >= len(detections):
            return JSONResponse(status_code=400, content={"success": False, "error": "Invalid detection index"})

        # Draw image with highlighted detection
        annotated_image = draw_detections_with_highlight(file_path, detections, highlight_idx=detection_idx,
                                                         scale_factor=1.5)

        if annotated_image is not None:
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            _, buffer = cv2.imencode('.jpg', annotated_image, encode_params)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            return JSONResponse(content={"success": True, "image_base64": image_base64})
        else:
            return JSONResponse(status_code=500, content={"success": False, "error": "Failed to generate image"})

    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True, "device": str(device)}


# ============================================
# HTML UI
# ============================================

def get_html_ui():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes">
    <title>تشخيص أمراض الكبد بالذكاء الاصطناعي - YOLOv5</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Cairo', 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1600px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: white; font-size: 2.5rem; margin-bottom: 10px; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); }
        .header p { color: rgba(255,255,255,0.9); font-size: 1.1rem; }

        .two-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 25px; }
        @media (max-width: 900px) { .two-columns { grid-template-columns: 1fr; } }

        .card {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
            transition: transform 0.3s, box-shadow 0.3s;
            height: fit-content;
        }
        .card:hover { transform: translateY(-5px); box-shadow: 0 30px 50px rgba(0,0,0,0.15); }
        .card-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 18px 25px;
            font-size: 1.2rem;
            font-weight: 600;
        }
        .card-body { padding: 20px; }

        .upload-area {
            border: 3px dashed #764ba2;
            border-radius: 15px;
            padding: 30px;
            text-align: center;
            cursor: pointer;
            background: #f8f9ff;
            transition: all 0.3s;
        }
        .upload-area:hover { background: #f0f2ff; border-color: #667eea; }
        .upload-area.drag-over { background: #e8ecff; border-color: #667eea; }
        .upload-area input[type=file] { display: none; }
        .upload-icon { font-size: 3.5rem; margin-bottom: 10px; }
        .upload-area label { cursor: pointer; font-size: 1rem; color: #764ba2; font-weight: 600; }
        .upload-area p { color: #718096; margin-top: 8px; font-size: 0.85rem; }

        #preview {
            margin-top: 15px;
            max-width: 100%;
            border-radius: 10px;
            display: none;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }

        .btn {
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-family: 'Cairo', sans-serif;
            font-weight: 600;
            transition: all 0.3s;
        }
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 24px;
            font-size: 1rem;
            width: 100%;
            margin-top: 15px;
        }
        .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(102,126,234,0.4); }
        .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

        .image-viewer {
            position: relative;
            background: #1a1a2e;
            border-radius: 15px;
            padding: 10px;
        }
        .image-container-zoom {
            position: relative;
            overflow: auto;
            max-height: 500px;
            background: #0f0f1a;
            border-radius: 10px;
            cursor: grab;
        }
        .image-container-zoom:active { cursor: grabbing; }
        .zoomable-image { width: auto; height: auto; max-width: none; transition: transform 0.2s ease; display: block; margin: 0 auto; }

        .zoom-controls {
            display: flex;
            justify-content: center;
            gap: 12px;
            margin-top: 15px;
            flex-wrap: wrap;
        }
        .zoom-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 50px;
            padding: 6px 18px;
            cursor: pointer;
            font-family: 'Cairo', sans-serif;
            font-weight: 600;
            font-size: 0.85rem;
            transition: all 0.3s;
        }
        .zoom-btn:hover { transform: scale(1.05); }
        .zoom-level {
            background: white;
            color: #764ba2;
            border-radius: 50px;
            padding: 6px 18px;
            font-weight: bold;
            font-size: 0.85rem;
        }

        .detections-list {
            max-height: 450px;
            overflow-y: auto;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 8px;
        }
        .detection-item {
            background: #f7fafc;
            border-radius: 10px;
            padding: 12px;
            margin-bottom: 8px;
            border-right: 4px solid;
            transition: all 0.3s;
            cursor: pointer;
        }
        .detection-item:hover {
            transform: translateX(-5px);
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .detection-item.highlighted {
            background: #e8ecff;
            border-right-width: 6px;
            box-shadow: 0 2px 12px rgba(102,126,234,0.3);
        }
        .detection-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .detection-num {
            background: #764ba2;
            color: white;
            border-radius: 50px;
            padding: 2px 10px;
            font-size: 0.75rem;
            font-weight: bold;
        }
        .detection-name { font-weight: bold; font-size: 1rem; }
        .detection-confidence { font-size: 0.85rem; color: #718096; margin-top: 5px; }
        .detection-bbox { font-size: 0.7rem; color: #a0aec0; margin-top: 3px; }

        .stats {
            background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%);
            border-radius: 12px;
            padding: 15px;
            margin-bottom: 20px;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(100px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }
        .stat-item {
            text-align: center;
            padding: 8px;
            background: white;
            border-radius: 10px;
        }
        .stat-count { font-size: 1.5rem; font-weight: bold; color: #764ba2; }
        .stat-label { font-size: 0.75rem; color: #718096; }

        .primary-diagnosis {
            text-align: center;
            padding: 15px;
            background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%);
            border-radius: 15px;
            margin-bottom: 20px;
        }
        .primary-label { font-size: 0.9rem; color: #718096; }
        .primary-value { font-size: 1.6rem; font-weight: bold; color: #2d3748; }
        .confidence-bar {
            background: #e2e8f0;
            border-radius: 20px;
            height: 25px;
            overflow: hidden;
            margin: 10px 0;
        }
        .confidence-fill {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            height: 100%;
            border-radius: 20px;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 10px;
            color: white;
            font-weight: bold;
            font-size: 0.8rem;
            transition: width 0.5s ease;
        }

        .alert {
            padding: 12px;
            border-radius: 10px;
            margin-top: 15px;
            font-size: 0.9rem;
        }
        .alert-success { background: #c6f6d5; color: #276749; border-right: 4px solid #38a169; }
        .alert-warning { background: #fed7d7; color: #c53030; border-right: 4px solid #e53e3e; }
        .alert-info { background: #bee3f8; color: #2c5282; border-right: 4px solid #3182ce; }

        .spinner { display: none; text-align: center; padding: 15px; }
        .spinner::after {
            content: "";
            display: inline-block;
            width: 30px;
            height: 30px;
            border: 3px solid #e2e8f0;
            border-top: 3px solid #764ba2;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

        .detections-list::-webkit-scrollbar { width: 6px; }
        .detections-list::-webkit-scrollbar-track { background: #e2e8f0; border-radius: 10px; }
        .detections-list::-webkit-scrollbar-thumb { background: #764ba2; border-radius: 10px; }

        .top-badge {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            border-radius: 50px;
            padding: 2px 8px;
            font-size: 0.7rem;
            margin-right: 8px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🩺 تشخيص أمراض الكبد بالذكاء الاصطناعي</h1>
            <p>نظام متقدم لتشخيص أمراض الكبد باستخدام نموذج YOLOv5 Deep Learning</p>
        </div>

        <div class="card" style="margin-bottom: 25px;">
            <div class="card-header">📷 رفع صورة أشعة الكبد</div>
            <div class="card-body">
                <div class="upload-area" id="upload-area">
                    <div class="upload-icon">📁</div>
                    <label>اضغط هنا لاختيار صورة الأشعة</label>
                    <input type="file" id="file-input" accept="image/*">
                    <p>أو اسحب وأفلت الصورة هنا</p>
                </div>
                <img id="preview" alt="معاينة الصورة">
                <button class="btn btn-primary" id="analyze-btn" disabled>🔬 تحليل الصورة وتشخيص الحالة</button>
                <div class="spinner" id="spinner"></div>
            </div>
        </div>

        <div id="results" style="display: none;">
            <div class="two-columns">
                <div class="card">
                    <div class="card-header">🖼️ الصورة بعد التحليل <span style="font-size:0.8rem;">(اضغط على أي منطقة لتظليلها)</span></div>
                    <div class="card-body">
                        <div class="image-viewer">
                            <div class="image-container-zoom" id="image-container">
                                <img id="result-image" class="zoomable-image" alt="الصورة بعد التحليل">
                            </div>
                            <div class="zoom-controls">
                                <button class="zoom-btn" id="zoom-out">- تصغير</button>
                                <button class="zoom-btn" id="zoom-in">+ تكبير</button>
                                <button class="zoom-btn" id="zoom-reset">⟳ إعادة تعيين</button>
                                <span class="zoom-level" id="zoom-level">100%</span>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="card">
                    <div class="card-header">📊 نتيجة التحليل - أفضل 6 مناطق</div>
                    <div class="card-body">
                        <div id="diagnosis-content"></div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const uploadArea = document.getElementById('upload-area');
        const fileInput = document.getElementById('file-input');
        const preview = document.getElementById('preview');
        const analyzeBtn = document.getElementById('analyze-btn');
        const spinner = document.getElementById('spinner');
        const resultsDiv = document.getElementById('results');
        const diagnosisContent = document.getElementById('diagnosis-content');
        const resultImage = document.getElementById('result-image');
        const imageContainer = document.getElementById('image-container');

        let currentFile = null;
        let currentZoom = 1;
        let currentFileId = null;
        let currentDetections = [];
        let currentHighlightedIdx = -1;

        // Zoom functionality
        function updateZoom() {
            resultImage.style.transform = `scale(${currentZoom})`;
            document.getElementById('zoom-level').textContent = `${Math.round(currentZoom * 100)}%`;
        }

        document.getElementById('zoom-in').addEventListener('click', () => {
            if (currentZoom < 3) { currentZoom += 0.25; updateZoom(); }
        });
        document.getElementById('zoom-out').addEventListener('click', () => {
            if (currentZoom > 0.5) { currentZoom -= 0.25; updateZoom(); }
        });
        document.getElementById('zoom-reset').addEventListener('click', () => {
            currentZoom = 1; updateZoom();
            imageContainer.scrollTop = 0; imageContainer.scrollLeft = 0;
        });

        // Drag to pan
        let isDragging = false, startX, startY, scrollLeft, scrollTop;
        imageContainer.addEventListener('mousedown', (e) => {
            isDragging = true;
            imageContainer.style.cursor = 'grabbing';
            startX = e.pageX - imageContainer.offsetLeft;
            startY = e.pageY - imageContainer.offsetTop;
            scrollLeft = imageContainer.scrollLeft;
            scrollTop = imageContainer.scrollTop;
        });
        imageContainer.addEventListener('mouseleave', () => { isDragging = false; imageContainer.style.cursor = 'grab'; });
        imageContainer.addEventListener('mouseup', () => { isDragging = false; imageContainer.style.cursor = 'grab'; });
        imageContainer.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            e.preventDefault();
            const x = e.pageX - imageContainer.offsetLeft;
            const y = e.pageY - imageContainer.offsetTop;
            imageContainer.scrollLeft = scrollLeft - (x - startX) * 1.5;
            imageContainer.scrollTop = scrollTop - (y - startY) * 1.5;
        });

        // File handling
        fileInput.addEventListener('change', (e) => { if (e.target.files.length > 0) handleFile(e.target.files[0]); });
        uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.classList.add('drag-over'); });
        uploadArea.addEventListener('dragleave', () => { uploadArea.classList.remove('drag-over'); });
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('drag-over');
            if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
        });
        uploadArea.addEventListener('click', () => { fileInput.click(); });

        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('الرجاء اختيار ملف صورة صالح (jpg, png, jpeg)');
                return;
            }
            currentFile = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                preview.src = e.target.result;
                preview.style.display = 'block';
                analyzeBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        }

        async function highlightDetection(idx) {
            if (!currentFileId || currentHighlightedIdx === idx) return;
            currentHighlightedIdx = idx;

            try {
                const response = await fetch(`/highlight/${currentFileId}/${idx}`, { method: 'POST' });
                const data = await response.json();
                if (data.success && data.image_base64) {
                    resultImage.src = `data:image/jpeg;base64,${data.image_base64}`;

                    // Update active state in list
                    document.querySelectorAll('.detection-item').forEach((item, i) => {
                        if (i == idx) item.classList.add('highlighted');
                        else item.classList.remove('highlighted');
                    });
                }
            } catch (error) {
                console.error('Highlight error:', error);
            }
        }

        analyzeBtn.addEventListener('click', async () => {
            if (!currentFile) return;
            analyzeBtn.disabled = true;
            spinner.style.display = 'block';
            resultsDiv.style.display = 'none';

            const formData = new FormData();
            formData.append('file', currentFile);

            try {
                const response = await fetch('/predict', { method: 'POST', body: formData });
                const data = await response.json();

                if (data.success) {
                    currentFileId = data.file_id;
                    currentDetections = data.detections;
                    currentHighlightedIdx = -1;
                    displayResults(data);
                } else {
                    displayError(data.error || 'حدث خطأ أثناء تحليل الصورة');
                }
            } catch (error) {
                displayError('خطأ في الاتصال بالخادم: ' + error.message);
            } finally {
                analyzeBtn.disabled = false;
                spinner.style.display = 'none';
            }
        });

        function displayResults(data) {
            const primary = data.primary_diagnosis;
            const topDetections = data.top_detections || data.detections;
            const diseaseCounts = data.disease_counts;

            let alertClass = 'alert-info';
            let alertMessage = '';
            if (primary.disease_en === 'healthy') {
                alertClass = 'alert-success';
                alertMessage = '✅ الحالة سليمة - لا توجد علامات مرضية';
            } else if (primary.disease_en === 'fatty_liver') {
                alertClass = 'alert-warning';
                alertMessage = '⚠️ تم اكتشاف كبد دهني - ينصح بالمتابعة مع الطبيب';
            } else if (primary.disease_en === 'hepatitis') {
                alertClass = 'alert-warning';
                alertMessage = '⚠️ تم اكتشاف التهاب الكبد - ينصح بالفحص السريري';
            } else if (primary.disease_en === 'cirrhosis') {
                alertClass = 'alert-warning';
                alertMessage = '⚠️ تم اكتشاف تليف الكبد - يرجى استشارة الطبيب فوراً';
            } else {
                alertClass = 'alert-info';
                alertMessage = '📋 تم تحليل الصورة بنجاح';
            }

            const diseaseNames = {
                'healthy': 'سليم', 'fatty_liver': 'كبد دهني',
                'cirrhosis': 'تليف الكبد', 'hepatitis': 'التهاب الكبد'
            };

            let statsHtml = `<div class="stats"><div style="font-weight: bold; margin-bottom: 10px;">📈 إحصائيات المناطق المكتشفة:</div><div class="stats-grid">`;
            for (const [disease, count] of Object.entries(diseaseCounts)) {
                statsHtml += `<div class="stat-item"><div class="stat-count">${count}</div><div class="stat-label">${diseaseNames[disease] || disease}</div></div>`;
            }
            statsHtml += `</div></div>`;

            let primaryHtml = `
                <div class="primary-diagnosis">
                    <div class="primary-label">🧠 التشخيص الرئيسي</div>
                    <div class="primary-value">${primary.disease_ar}</div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${primary.confidence * 100}%">
                            ${(primary.confidence * 100).toFixed(1)}%
                        </div>
                    </div>
                </div>
            `;

            let detectionsHtml = `
                <div class="detections-list">
                    <div style="font-weight: bold; margin-bottom: 12px;">
                        🔍 أفضل ${topDetections.length} منطقة حسب نسبة الثقة:
                    </div>
            `;

            topDetections.forEach((det, idx) => {
                const bbox = det.bbox;
                detectionsHtml += `
                    <div class="detection-item" style="border-right-color: rgb(${det.color_rgb[0]}, ${det.color_rgb[1]}, ${det.color_rgb[2]})" onclick="highlightDetection(${idx})">
                        <div class="detection-header">
                            <div>
                                <span class="detection-num">#${idx + 1}</span>
                                <span class="detection-name">${det.disease_ar}</span>
                                ${idx < 3 ? '<span class="top-badge">🏆 TOP</span>' : ''}
                            </div>
                            <span>${(det.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div class="detection-confidence">نسبة الثقة: ${(det.confidence * 100).toFixed(1)}%</div>
                        <div class="detection-bbox">الموقع: (${bbox[0]}, ${bbox[1]}) إلى (${bbox[2]}, ${bbox[3]})</div>
                    </div>
                `;
            });

            detectionsHtml += `</div><div style="margin-top: 10px; font-size: 0.75rem; color: #718096; text-align: center;">💡 اضغط على أي منطقة لتظليلها على الصورة</div>`;

            diagnosisContent.innerHTML = statsHtml + primaryHtml + detectionsHtml + `<div class="${alertClass} alert">${alertMessage}</div>`;

            if (data.image_base64) {
                resultImage.src = `data:image/jpeg;base64,${data.image_base64}`;
                resultImage.onload = () => { currentZoom = 1; updateZoom(); };
            }

            resultsDiv.style.display = 'block';
            resultsDiv.scrollIntoView({ behavior: 'smooth' });
        }

        function displayError(errorMessage) {
            diagnosisContent.innerHTML = `<div class="alert alert-warning">❌ حدث خطأ: ${errorMessage}<br><br><strong>نصائح:</strong><ul style="margin-top: 10px; margin-right: 20px;"><li>تأكد من أن الصورة واضحة وملونة</li><li>يفضل استخدام صور أشعة الكبد (CT Scan، Ultrasound، MRI)</li><li>حجم الصورة يجب أن يكون مناسباً (يفضل أكبر من 200 بكسل)</li></ul></div>`;
            resultsDiv.style.display = 'block';
        }
    </script>
</body>
</html>
    """


# ============================================
# Run the app
# ============================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("🩺 Liver Disease Detection API")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model loaded: {os.path.exists('models/best_liver_disease_model.pth')}")
    print("\n🚀 Starting server...")
    print("📱 Open your browser at: http://localhost:8000")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)