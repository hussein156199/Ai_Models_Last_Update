# ============================================
# تطبيق تشخيص أمراض الكبد - 4 أمراض (نسخة محسنة بالكامل)
# Liver Disease Detection API - Complete Enhanced Version
# ============================================

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import os
import uuid
import shutil
import base64
from datetime import datetime
from typing import List, Dict

# ============================================
# إعداد التطبيق
# ============================================
app = FastAPI(title="Liver Disease Detection - 4 Diseases",
              description="الكشف عن: Ballooning, Fibrosis, Inflammation, Steatosis")

# إنشاء المجلدات اللازمة
UPLOAD_DIR = "uploads"
RESULT_DIR = "results"
MODELS_DIR = "models"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================
# تحميل النموذج المدرب
# ============================================
model_path = "models/best.pt"

if not os.path.exists(model_path):
    print(f"⚠️ تحذير: النموذج غير موجود في {model_path}")
    print("الرجاء التأكد من وجود ملف best.pt في مجلد models/")
    model = None
else:
    try:
        device = "cuda" if __import__('torch').cuda.is_available() else "cpu"
        print(f"🔄 جاري تحميل النموذج من {model_path}...")
        print(f"📱 الجهاز المستخدم: {device}")
        model = YOLO(model_path)
        print("✅ تم تحميل النموذج بنجاح!")
    except Exception as e:
        print(f"❌ خطأ في تحميل النموذج: {e}")
        model = None

# ============================================
# تعريفات الأمراض والألوان
# ============================================

# أسماء الأمراض (إنجليزي - عربي)
DISEASE_NAMES = {
    'ballooning': {'en': 'Ballooning', 'ar': 'تضخم الخلايا'},
    'fibrosis': {'en': 'Fibrosis', 'ar': 'تليف الكبد'},
    'inflammation': {'en': 'Inflammation', 'ar': 'التهاب الكبد'},
    'steatosis': {'en': 'Steatosis', 'ar': 'كبد دهني'}
}

# ألوان لكل مرض (BGR format لـ OpenCV)
COLORS_BGR = {
    'ballooning': (100, 100, 255),  # أحمر
    'fibrosis': (100, 255, 100),  # أخضر
    'inflammation': (255, 100, 100),  # أزرق
    'steatosis': (100, 255, 255)  # أصفر
}

# ألوان RGB للواجهة
COLORS_RGB = {
    'ballooning': (255, 100, 100),
    'fibrosis': (100, 255, 100),
    'inflammation': (100, 100, 255),
    'steatosis': (255, 255, 100)
}


# ============================================
# دوال المساعدة
# ============================================

def draw_detections(image_path: str, detections: List[Dict], highlight_idx: int = None, save_path: str = None,
                    scale_factor: float = 1.0) -> np.ndarray:
    """رسم المربعات على الصورة مع إمكانية تظليل منطقة محددة"""
    image = cv2.imread(image_path)
    if image is None:
        return None

    # تكبير الصورة إذا لزم الأمر
    if scale_factor != 1.0:
        new_w = int(image.shape[1] * scale_factor)
        new_h = int(image.shape[0] * scale_factor)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # تكبير الإحداثيات أيضاً
        scaled_detections = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            scaled_detections.append({
                **det,
                'bbox': [int(x1 * scale_factor), int(y1 * scale_factor),
                         int(x2 * scale_factor), int(y2 * scale_factor)]
            })
        detections = scaled_detections

    thickness = max(3, int(min(image.shape[0], image.shape[1]) / 200))
    font_scale = max(0.7, min(image.shape[0], image.shape[1]) / 400)

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det['bbox']
        disease_en = det['disease_en']
        confidence = det['confidence']
        disease_ar = det['disease_ar']
        disease_name_en = DISEASE_NAMES[disease_en]['en']
        color = COLORS_BGR.get(disease_en, (0, 255, 0))

        # تظليل المنطقة المحددة باللون الأحمر
        is_highlighted = (highlight_idx is not None and i == highlight_idx)

        if is_highlighted:
            # مربع أحمر سميك مع تظليل
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness + 2)
            # إضافة طبقة شفافة حمراء
            overlay = image.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
        else:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # رقم المنطقة
        label_num = f"#{i + 1}"
        (num_w, num_h), _ = cv2.getTextSize(label_num, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, thickness - 1)
        cv2.rectangle(image, (x1, y1 - num_h - 10), (x1 + num_w + 10, y1), color, -1)
        cv2.putText(image, label_num, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255),
                    thickness - 1)

        # النص: الاسم بالانجليزي والعربي مع الثقة
        label = f"{disease_name_en} | {disease_ar}: {confidence:.2%}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        label_y = y1 - num_h - 15
        if label_y - label_h < 0:
            label_y = y2 + label_h + 10

        cv2.rectangle(image, (x1, label_y - label_h - 8), (x1 + label_w + 15, label_y + 5), color, -1)
        cv2.putText(image, label, (x1 + 8, label_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    if save_path:
        cv2.imwrite(save_path, image)

    return image


# ============================================
# واجهة API
# ============================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """الصفحة الرئيسية"""
    return get_html_ui()


@app.get("/health")
async def health_check():
    """التحقق من صحة الخادم"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_path": model_path if model else None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """تحليل الصورة والكشف عن الأمراض"""

    if model is None:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "النموذج غير موجود. الرجاء التأكد من وجود ملف best.pt في مجلد models/"
            }
        )

    try:
        # حفظ الملف المرفوع
        file_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file_id}_{file.filename}"
        file_path = os.path.join(UPLOAD_DIR, filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # تنفيذ التنبؤ
        results = model(file_path, conf=0.25, iou=0.45)

        # استخراج النتائج
        detections = []

        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    disease_en = model.names[class_id]

                    if disease_en not in DISEASE_NAMES:
                        continue

                    disease_ar = DISEASE_NAMES[disease_en]['ar']

                    detections.append({
                        'disease_en': disease_en,
                        'disease_ar': disease_ar,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2],
                        'color_rgb': COLORS_RGB.get(disease_en, (255, 255, 255))
                    })

        # ترتيب النتائج حسب الثقة
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

        # رسم الصورة مع المربعات (بدون تظليل)
        annotated_image = draw_detections(file_path, detections, highlight_idx=None, scale_factor=1.0)

        # تحويل الصورة إلى base64
        if annotated_image is not None:
            # تكبير الصورة للعرض (1.5 مرة)
            display_image = cv2.resize(annotated_image,
                                       (int(annotated_image.shape[1] * 1.5),
                                        int(annotated_image.shape[0] * 1.5)))
            _, buffer = cv2.imencode('.jpg', display_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            image_base64 = base64.b64encode(buffer).decode('utf-8')
        else:
            image_base64 = None

        # إحصائيات الأمراض
        disease_counts = {}
        for det in detections:
            disease = det['disease_en']
            disease_counts[disease] = disease_counts.get(disease, 0) + 1

        # التشخيص الرئيسي
        primary_diagnosis = None
        if detections:
            primary = detections[0]
            primary_diagnosis = {
                'disease_en': primary['disease_en'],
                'disease_ar': primary['disease_ar'],
                'disease_name_en': DISEASE_NAMES[primary['disease_en']]['en'],
                'confidence': primary['confidence']
            }

        # تخزين مؤقت للبيانات
        if not hasattr(app, 'temp_cache'):
            app.temp_cache = {}
        app.temp_cache[file_id] = {
            'file_path': file_path,
            'detections': detections
        }

        return JSONResponse(content={
            "success": True,
            "detections": detections,
            "top_detections": detections[:8],
            "image_base64": image_base64,
            "num_detections": len(detections),
            "disease_counts": disease_counts,
            "primary_diagnosis": primary_diagnosis,
            "file_id": file_id,
            "message": f"تم اكتشاف {len(detections)} منطقة"
        })

    except Exception as e:
        print(f"❌ خطأ: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )


@app.post("/highlight/{file_id}/{detection_idx}")
async def highlight_detection(file_id: str, detection_idx: int):
    """تظليل منطقة محددة في الصورة"""
    try:
        if not hasattr(app, 'temp_cache') or file_id not in app.temp_cache:
            return JSONResponse(status_code=404, content={"success": False, "error": "انتهت الجلسة"})

        cache_data = app.temp_cache[file_id]
        file_path = cache_data['file_path']
        detections = cache_data['detections']

        if detection_idx < 0 or detection_idx >= len(detections):
            return JSONResponse(status_code=400, content={"success": False, "error": "رقم المنطقة غير صحيح"})

        # رسم الصورة مع تظليل المنطقة المحددة
        annotated_image = draw_detections(file_path, detections, highlight_idx=detection_idx, scale_factor=1.0)

        if annotated_image is not None:
            # تكبير الصورة للعرض
            display_image = cv2.resize(annotated_image,
                                       (int(annotated_image.shape[1] * 1.5),
                                        int(annotated_image.shape[0] * 1.5)))
            _, buffer = cv2.imencode('.jpg', display_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            return JSONResponse(content={"success": True, "image_base64": image_base64})
        else:
            return JSONResponse(status_code=500, content={"success": False, "error": "فشل إنشاء الصورة"})

    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


# ============================================
# واجهة المستخدم HTML (النسخة المحسنة بالكامل)
# ============================================

def get_html_ui():
    return """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes">
    <title>تشخيص أمراض الكبد - 4 أمراض</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Cairo', sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container { max-width: 1600px; margin: 0 auto; }

        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: white; font-size: 2.5rem; margin-bottom: 10px; }
        .header p { color: rgba(255,255,255,0.8); font-size: 1.1rem; }

        .card {
            background: white;
            border-radius: 20px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .card h3 {
            color: #2d3748;
            margin-bottom: 20px;
            font-size: 1.3rem;
            border-right: 4px solid #e94560;
            padding-right: 15px;
        }

        .upload-area {
            border: 3px dashed #e94560;
            border-radius: 15px;
            padding: 50px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            background: #f8f9ff;
        }

        .upload-area:hover { background: #f0f2ff; border-color: #0f3460; }
        .upload-area input { display: none; }
        .upload-icon { font-size: 4rem; margin-bottom: 15px; }

        .btn {
            background: linear-gradient(135deg, #e94560 0%, #0f3460 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 14px 30px;
            font-size: 1rem;
            cursor: pointer;
            width: 100%;
            margin-top: 20px;
            font-family: 'Cairo', sans-serif;
            font-weight: 600;
            transition: all 0.3s;
        }

        .btn:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 5px 20px rgba(233,69,96,0.4); }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }

        .image-viewer {
            background: #1a1a2e;
            border-radius: 15px;
            padding: 15px;
        }

        .image-container {
            position: relative;
            overflow: auto;
            max-height: 550px;
            background: #0f0f1a;
            border-radius: 10px;
            cursor: grab;
            text-align: center;
        }

        .image-container:active { cursor: grabbing; }

        .zoomable-image {
            width: auto;
            height: auto;
            max-width: none;
            transition: transform 0.2s ease;
            display: block;
            margin: 0 auto;
        }

        .zoom-controls {
            display: flex;
            justify-content: center;
            gap: 12px;
            margin-top: 15px;
            flex-wrap: wrap;
        }

        .zoom-btn {
            background: linear-gradient(135deg, #e94560 0%, #0f3460 100%);
            color: white;
            border: none;
            border-radius: 50px;
            padding: 8px 20px;
            cursor: pointer;
            font-family: 'Cairo', sans-serif;
            font-weight: 600;
        }

        .zoom-btn:hover { transform: scale(1.05); }
        .zoom-level { background: white; color: #e94560; border-radius: 50px; padding: 8px 20px; font-weight: bold; }

        .two-columns { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 25px; }
        @media (max-width: 900px) { .two-columns { grid-template-columns: 1fr; } }

        .detections-list { max-height: 450px; overflow-y: auto; }

        .detection-item {
            background: #f7fafc;
            border-radius: 12px;
            padding: 15px;
            margin-bottom: 12px;
            border-right: 5px solid;
            transition: all 0.3s;
            cursor: pointer;
        }

        .detection-item:hover { transform: translateX(-5px); box-shadow: 0 4px 12px rgba(0,0,0,0.15); }
        .detection-item.highlighted { background: #ffe8e8; border-right-width: 8px; box-shadow: 0 4px 15px rgba(233,69,96,0.3); }

        .detection-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }

        .detection-number {
            background: #e94560;
            color: white;
            border-radius: 50px;
            padding: 3px 12px;
            font-size: 0.8rem;
            font-weight: bold;
        }

        .detection-name-en { font-weight: bold; font-size: 1rem; }
        .detection-name-ar { font-size: 0.85rem; color: #718096; margin-top: 5px; }
        .detection-confidence { font-size: 0.8rem; margin-top: 8px; font-weight: bold; }
        .detection-location { font-size: 0.7rem; color: #a0aec0; margin-top: 5px; }

        .confidence-bar { background: #e2e8f0; border-radius: 20px; height: 8px; overflow: hidden; margin: 10px 0; }
        .confidence-fill { height: 100%; border-radius: 20px; transition: width 0.5s ease; }

        .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 15px 0; }

        .stat-item {
            text-align: center;
            padding: 12px;
            background: linear-gradient(135deg, #f8f9ff 0%, #f0f2ff 100%);
            border-radius: 12px;
        }

        .stat-count { font-size: 2rem; font-weight: bold; }
        .stat-label { font-size: 0.75rem; color: #718096; margin-top: 5px; }

        .primary-diagnosis {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #e9456020 0%, #0f346020 100%);
            border-radius: 15px;
            margin: 15px 0;
        }

        .primary-value-en { font-size: 1.4rem; font-weight: bold; }
        .primary-value-ar { font-size: 1.2rem; color: #718096; margin-top: 5px; }
        .primary-confidence { margin-top: 10px; }

        .legend {
            display: flex;
            gap: 15px;
            margin-top: 15px;
            padding: 12px;
            background: #f7fafc;
            border-radius: 12px;
            flex-wrap: wrap;
            justify-content: center;
        }

        .legend-item { display: flex; align-items: center; gap: 8px; font-size: 0.8rem; }
        .legend-color { width: 24px; height: 24px; border-radius: 6px; }

        .alert { padding: 15px; border-radius: 12px; margin-top: 15px; }
        .alert-success { background: #c6f6d5; color: #276749; border-right: 4px solid #38a169; }
        .alert-warning { background: #fed7d7; color: #c53030; border-right: 4px solid #e53e3e; }

        .spinner { display: none; text-align: center; padding: 20px; }
        .spinner::after {
            content: "";
            display: inline-block;
            width: 40px;
            height: 40px;
            border: 4px solid #e2e8f0;
            border-top: 4px solid #e94560;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

        #preview { max-width: 100%; margin-top: 15px; display: none; border-radius: 10px; }

        .footer { text-align: center; margin-top: 30px; color: rgba(255,255,255,0.6); font-size: 0.85rem; }

        /* ألوان خاصة لكل مرض */
        .border-ballooning { border-right-color: rgb(255, 100, 100); }
        .border-fibrosis { border-right-color: rgb(100, 255, 100); }
        .border-inflammation { border-right-color: rgb(100, 100, 255); }
        .border-steatosis { border-right-color: rgb(255, 255, 100); }

        .fill-ballooning { background: rgb(255, 100, 100); }
        .fill-fibrosis { background: rgb(100, 255, 100); }
        .fill-inflammation { background: rgb(100, 100, 255); }
        .fill-steatosis { background: rgb(255, 255, 100); }

        .text-ballooning { color: rgb(255, 100, 100); }
        .text-fibrosis { color: rgb(100, 255, 100); }
        .text-inflammation { color: rgb(100, 100, 255); }
        .text-steatosis { color: rgb(255, 255, 100); }

        .stat-ballooning .stat-count { color: rgb(255, 100, 100); }
        .stat-fibrosis .stat-count { color: rgb(100, 255, 100); }
        .stat-inflammation .stat-count { color: rgb(100, 100, 255); }
        .stat-steatosis .stat-count { color: rgb(255, 255, 100); }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🩺 تشخيص أمراض الكبد بالذكاء الاصطناعي</h1>
            <p>الكشف عن: <span style="color: rgb(255,100,100);">Ballooning (تضخم)</span> | <span style="color: rgb(100,255,100);">Fibrosis (تليف)</span> | <span style="color: rgb(100,100,255);">Inflammation (التهاب)</span> | <span style="color: rgb(255,255,100);">Steatosis (دهني)</span></p>
        </div>

        <div class="card">
            <h3>📷 رفع صورة الأشعة</h3>
            <div class="upload-area" id="upload-area">
                <div class="upload-icon">📁</div>
                <label>اضغط هنا لاختيار صورة الأشعة</label>
                <input type="file" id="file-input" accept="image/*">
                <p style="color: #718096; margin-top: 10px;">أو اسحب وأفلت الصورة هنا</p>
            </div>
            <img id="preview" alt="معاينة الصورة">
            <button class="btn" id="analyze-btn" disabled>🔬 تحليل الصورة وتشخيص الحالة</button>
            <div class="spinner" id="spinner"></div>
        </div>

        <div id="results" style="display: none;">
            <div class="two-columns">
                <div class="card">
                    <h3>🖼️ الصورة بعد التحليل</h3>
                    <div class="image-viewer">
                        <div class="image-container" id="image-container">
                            <img id="result-image" class="zoomable-image" alt="نتيجة التحليل">
                        </div>
                        <div class="zoom-controls">
                            <button class="zoom-btn" id="zoom-out">- تصغير</button>
                            <button class="zoom-btn" id="zoom-in">+ تكبير</button>
                            <button class="zoom-btn" id="zoom-reset">⟳ إعادة تعيين</button>
                            <span class="zoom-level" id="zoom-level">100%</span>
                        </div>
                        <p style="color: #a0aec0; font-size: 0.75rem; margin-top: 10px; text-align: center;">
                            💡 اضغط على أي منطقة في القائمة لتظليلها باللون الأحمر على الصورة
                        </p>
                    </div>
                </div>

                <div class="card">
                    <h3>📊 نتائج التحليل التفصيلية</h3>
                    <div id="diagnosis-content"></div>
                </div>
            </div>
        </div>

        <div class="footer">
            <p>⚡ يعمل بالذكاء الاصطناعي - YOLOv8 | تم تدريبه على 4 أمراض: Ballooning, Fibrosis, Inflammation, Steatosis</p>
        </div>
    </div>

    <script>
        // العناصر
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
        uploadArea.addEventListener('click', () => { fileInput.click(); });
        uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.classList.add('drag-over'); });
        uploadArea.addEventListener('dragleave', () => { uploadArea.classList.remove('drag-over'); });
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('drag-over');
            if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
        });

        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('الرجاء اختيار ملف صورة صالح (JPG, PNG, JPEG)');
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

        // Highlight detection
        async function highlightDetection(idx) {
            if (!currentFileId) return;
            try {
                const response = await fetch(`/highlight/${currentFileId}/${idx}`, { method: 'POST' });
                const data = await response.json();
                if (data.success && data.image_base64) {
                    resultImage.src = `data:image/jpeg;base64,${data.image_base64}`;
                    document.querySelectorAll('.detection-item').forEach((item, i) => {
                        if (i == idx) item.classList.add('highlighted');
                        else item.classList.remove('highlighted');
                    });
                }
            } catch (error) {
                console.error('Highlight error:', error);
            }
        }

        // Analyze image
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
                    displayResults(data);
                } else {
                    displayError(data.error);
                }
            } catch (error) {
                displayError(error.message);
            } finally {
                analyzeBtn.disabled = false;
                spinner.style.display = 'none';
            }
        });

        function displayResults(data) {
            const diseaseNames = {
                'ballooning': {'en': 'Ballooning', 'ar': 'تضخم الخلايا'},
                'fibrosis': {'en': 'Fibrosis', 'ar': 'تليف الكبد'},
                'inflammation': {'en': 'Inflammation', 'ar': 'التهاب الكبد'},
                'steatosis': {'en': 'Steatosis', 'ar': 'كبد دهني'}
            };

            const colors = {
                'ballooning': {rgb: '255,100,100', bg: '#ffe8e8'},
                'fibrosis': {rgb: '100,255,100', bg: '#e8ffe8'},
                'inflammation': {rgb: '100,100,255', bg: '#e8e8ff'},
                'steatosis': {rgb: '255,255,100', bg: '#ffffe8'}
            };

            // Stats
            let statsHtml = '<div class="stats-grid">';
            for (const [disease, count] of Object.entries(data.disease_counts)) {
                const color = colors[disease]?.rgb || '100,100,100';
                statsHtml += `<div class="stat-item stat-${disease}" style="border-bottom: 3px solid rgb(${color});">
                    <div class="stat-count" style="color: rgb(${color});">${count}</div>
                    <div class="stat-label">${diseaseNames[disease]?.ar || disease}</div>
                </div>`;
            }
            if (Object.keys(data.disease_counts).length === 0) {
                statsHtml = '<div class="alert alert-success">✅ لا توجد مناطق مكتشفة - الحالة سليمة</div>';
            } else {
                statsHtml += '</div>';
            }

            // Primary diagnosis
            let primaryHtml = '';
            if (data.primary_diagnosis && data.primary_diagnosis.confidence > 0) {
                const disease = data.primary_diagnosis.disease_en;
                const color = colors[disease]?.rgb || '233,69,96';
                primaryHtml = `
                    <div class="primary-diagnosis" style="border: 2px solid rgb(${color});">
                        <div style="font-size: 0.9rem; color: #718096;">🧠 التشخيص الرئيسي</div>
                        <div class="primary-value-en" style="color: rgb(${color});">${data.primary_diagnosis.disease_name_en}</div>
                        <div class="primary-value-ar">${data.primary_diagnosis.disease_ar}</div>
                        <div class="primary-confidence">
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${data.primary_diagnosis.confidence * 100}%; background: rgb(${color});"></div>
                            </div>
                            <div style="margin-top: 5px;">الثقة: ${(data.primary_diagnosis.confidence * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                `;
            }

            // Detections list
            let detectionsHtml = '<div class="detections-list"><strong>🔍 المناطق المكتشفة (اضغط على أي منطقة لتظليلها):</strong><br><br>';
            data.top_detections.forEach((det, idx) => {
                const diseaseInfo = diseaseNames[det.disease_en];
                const color = colors[det.disease_en]?.rgb || '100,100,100';
                detectionsHtml += `
                    <div class="detection-item border-${det.disease_en}" style="border-right-color: rgb(${color});" onclick="highlightDetection(${idx})">
                        <div class="detection-header">
                            <div>
                                <span class="detection-number">#${idx + 1}</span>
                                <span class="detection-name-en" style="color: rgb(${color});">${diseaseInfo?.en || det.disease_en}</span>
                            </div>
                            <span style="font-weight: bold; color: rgb(${color});">${(det.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div class="detection-name-ar">${diseaseInfo?.ar || det.disease_ar}</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: ${det.confidence * 100}%; background: rgb(${color});"></div>
                        </div>
                        <div class="detection-location">📍 الموقع: (${det.bbox[0]}, ${det.bbox[1]}) إلى (${det.bbox[2]}, ${det.bbox[3]})</div>
                    </div>
                `;
            });
            if (data.top_detections.length === 0) {
                detectionsHtml += '<div class="alert alert-success">✅ لم يتم اكتشاف أي أمراض في هذه الصورة</div>';
            }
            detectionsHtml += '</div>';

            // Legend
            const legendHtml = `
                <div class="legend">
                    <div class="legend-item"><div class="legend-color" style="background: rgb(255,100,100);"></div><span><strong>Ballooning</strong> (تضخم الخلايا)</span></div>
                    <div class="legend-item"><div class="legend-color" style="background: rgb(100,255,100);"></div><span><strong>Fibrosis</strong> (تليف الكبد)</span></div>
                    <div class="legend-item"><div class="legend-color" style="background: rgb(100,100,255);"></div><span><strong>Inflammation</strong> (التهاب الكبد)</span></div>
                    <div class="legend-item"><div class="legend-color" style="background: rgb(255,255,100);"></div><span><strong>Steatosis</strong> (كبد دهني)</span></div>
                </div>
            `;

            diagnosisContent.innerHTML = statsHtml + primaryHtml + detectionsHtml + legendHtml;

            if (data.image_base64) {
                resultImage.src = `data:image/jpeg;base64,${data.image_base64}`;
                resultImage.onload = () => { currentZoom = 1; updateZoom(); };
            }

            resultsDiv.style.display = 'block';
            resultsDiv.scrollIntoView({ behavior: 'smooth' });
        }

        function displayError(errorMessage) {
            diagnosisContent.innerHTML = `
                <div class="alert alert-warning">
                    ❌ حدث خطأ: ${errorMessage}
                    <br><br>
                    <strong>نصائح:</strong>
                    <ul style="margin-top: 10px; margin-right: 20px;">
                        <li>تأكد من وجود ملف best.pt في مجلد models/</li>
                        <li>تأكد من أن الصورة واضحة وملونة</li>
                        <li>يفضل استخدام صور أشعة الكبد (CT Scan، Ultrasound، MRI)</li>
                        <li>حجم الصورة يجب أن يكون مناسباً (أكبر من 200 بكسل)</li>
                    </ul>
                </div>
            `;
            resultsDiv.style.display = 'block';
        }
    </script>
</body>
</html>
    """


# ============================================
# تشغيل التطبيق
# ============================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("🩺 Liver Disease Detection API - Complete Enhanced Version")
    print("=" * 60)
    print(f"📂 مجلد النموذج: models/")
    print(f"📄 ملف النموذج: best.pt")
    print(f"✅ النموذج موجود: {os.path.exists('models/best.pt')}")
    print("\n🎨 ألوان الأمراض:")
    print("   🔴 Ballooning  (تضخم الخلايا)  -> أحمر")
    print("   🟢 Fibrosis    (تليف الكبد)    -> أخضر")
    print("   🔵 Inflammation (التهاب الكبد)  -> أزرق")
    print("   🟡 Steatosis   (كبد دهني)      -> أصفر")
    print("\n🚀 جاري تشغيل الخادم...")
    print("📱 افتح المتصفح على: http://localhost:8000")
    print("🔴 للايقاف: اضغط Ctrl+C")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8000)