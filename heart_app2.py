#--------------------------------------------------------------------------------------------------------------
"""
Heart Disease Prediction API with Beautiful Arabic Explanations
الكود الكامل مع شرح مبسط بالعربية
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import re
import cv2
import pytesseract
from typing import Optional, List, Dict
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Heart Disease Predictor")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Feature names
# -----------------------------
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# Feature information in Arabic
FEATURE_INFO_AR = {
    'age': {'name': 'العمر', 'icon': '🎂', 'unit': 'سنة', 'normal': '30-50', 'warning': '> 55'},
    'sex': {'name': 'الجنس', 'icon': '👤', 'values': {0: 'أنثى', 1: 'ذكر'}},
    'cp': {'name': 'ألم الصدر', 'icon': '❤️‍🩹',
           'values': {0: 'ذبحة نموذجية', 1: 'ذبحة غير نموذجية', 2: 'ألم غير ذبحي', 3: 'بدون أعراض'}},
    'trestbps': {'name': 'ضغط الدم', 'icon': '🩸', 'unit': 'مم زئبق', 'normal': '90-120', 'warning': '> 140'},
    'chol': {'name': 'الكوليسترول', 'icon': '🥩', 'unit': 'ملجم/دل', 'normal': '150-200', 'warning': '> 240'},
    'fbs': {'name': 'سكر الدم', 'icon': '🍬', 'values': {0: 'طبيعي', 1: 'مرتفع'}},
    'restecg': {'name': 'رسم القلب', 'icon': '📈', 'values': {0: 'طبيعي', 1: 'تشوهات', 2: 'تضخم'}},
    'thalach': {'name': 'أقصى نبض', 'icon': '💓', 'unit': 'نبضة/دقيقة', 'normal': '150-180', 'warning': '< 150'},
    'exang': {'name': 'ألم بالرياضة', 'icon': '🏃', 'values': {0: 'لا', 1: 'نعم'}},
    'oldpeak': {'name': 'انخفاض ST', 'icon': '📉', 'unit': 'مم', 'normal': '0-0.5', 'warning': '> 1.5'},
    'slope': {'name': 'ميل ST', 'icon': '📐', 'values': {0: 'صاعد', 1: 'مسطح', 2: 'هابط'}},
    'ca': {'name': 'الأوعية المسدودة', 'icon': '🫀', 'unit': 'وعاء', 'normal': '0', 'warning': '> 0'},
    'thal': {'name': 'الثلاسيميا', 'icon': '🧬', 'values': {1: 'طبيعي', 2: 'عيب ثابت', 3: 'عيب قابل للعكس'}}
}

# Default values
DEFAULT_VALUES = {
    'age': 55.0, 'sex': 1.0, 'cp': 1.0, 'trestbps': 130.0,
    'chol': 240.0, 'fbs': 0.0, 'restecg': 1.0, 'thalach': 150.0,
    'exang': 0.0, 'oldpeak': 1.0, 'slope': 1.0, 'ca': 0.0, 'thal': 2.0
}

# Risk weights for prediction
RISK_WEIGHTS = {
    'cp': 0.15, 'ca': 0.15, 'thalach': 0.14, 'oldpeak': 0.12, 'exang': 0.10,
    'trestbps': 0.08, 'thal': 0.07, 'age': 0.06, 'chol': 0.04, 'fbs': 0.03,
    'restecg': 0.03, 'slope': 0.02, 'sex': 0.01
}

# Recommendations in Arabic
RECOMMENDATIONS_AR = {
    'high': [
        "🏥 استشر طبيب قلب في أقرب وقت",
        "💊 التزم بتناول الأدوية الموصوفة",
        "🚭 أقلع عن التدخين فوراً",
        "🥗 اتبع نظام غذائي صحي للقلب",
        "🏃 ابدأ بممارسة رياضة المشي يومياً",
        "📊 راقب ضغط الدم والكوليسترول بانتظام"
    ],
    'medium': [
        "👨‍⚕️ راجع طبيبك لإجراء فحص شامل",
        "🥦 تناول المزيد من الخضروات والفواكه",
        "🏋️ مارس الرياضة 30 دقيقة يومياً",
        "😴 نم 7-8 ساعات يومياً",
        "🧘 مارس تمارين الاسترخاء والتأمل",
        "🍷 قلل من تناول الكحول والكافيين"
    ],
    'low': [
        "✅ حافظ على نمط حياتك الصحي",
        "🏃 استمر في ممارسة الرياضة بانتظام",
        "🥗 تناول طعاماً متوازناً",
        "📅 قم بفحص دوري سنوي",
        "😊 حافظ على صحتك النفسية",
        "👨‍👩‍👧 اقض وقتاً مع العائلة"
    ]
}


class PatientData(BaseModel):
    age: Optional[float] = None
    sex: Optional[float] = None
    cp: Optional[float] = None
    trestbps: Optional[float] = None
    chol: Optional[float] = None
    fbs: Optional[float] = None
    restecg: Optional[float] = None
    thalach: Optional[float] = None
    exang: Optional[float] = None
    oldpeak: Optional[float] = None
    slope: Optional[float] = None
    ca: Optional[float] = None
    thal: Optional[float] = None


# -----------------------------
# Prediction functions
# -----------------------------
def predict_heart_disease(input_values):
    """Calculate risk score"""
    risk = 0.20  # baseline

    for i, feature in enumerate(FEATURE_NAMES):
        val = input_values[i]
        weight = RISK_WEIGHTS.get(feature, 0)

        if feature == 'cp' and val >= 2:
            risk += weight
        elif feature == 'thalach' and val < 150:
            risk += weight * (1 - val / 180)
        elif feature == 'exang' and val == 1:
            risk += weight
        elif feature == 'oldpeak' and val > 1.5:
            risk += weight * min(val / 3, 1)
        elif feature == 'ca' and val > 0:
            risk += weight * min(val / 2, 1)
        elif feature == 'trestbps' and val > 140:
            risk += weight
        elif feature == 'fbs' and val == 1:
            risk += weight
        elif feature == 'age' and val > 60:
            risk += weight
        elif feature == 'thal' and val == 3:
            risk += weight
        elif feature == 'chol' and val > 240:
            risk += weight * 0.5

    return min(0.95, risk)


def get_risk_level(probability):
    if probability >= 0.65:
        return 'high', 'مرتفع', '🔴'
    elif probability >= 0.35:
        return 'medium', 'متوسط', '🟡'
    else:
        return 'low', 'منخفض', '🟢'


def analyze_feature_ar(feature, value):
    """Analyze feature and return Arabic explanation"""
    info = FEATURE_INFO_AR.get(feature, {'name': feature, 'icon': '📊'})

    # Get display value
    if feature in ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']:
        display_value = info.get('values', {}).get(int(value), str(value))
    else:
        display_value = f"{value} {info.get('unit', '')}"

    # Determine status
    status = 'info'
    status_text = 'تم الفحص'
    status_icon = 'ℹ️'

    if feature == 'age' and value > 55:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'trestbps' and value > 140:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'chol' and value > 240:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'thalach' and value < 150:
        status, status_text, status_icon = 'warning', '⚠️ منخفض', '🔴'
    elif feature == 'oldpeak' and value > 1.5:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'ca' and value > 0:
        status, status_text, status_icon = 'warning', '⚠️ غير طبيعي', '🔴'
    elif feature == 'cp' and value >= 2:
        status, status_text, status_icon = 'warning', '⚠️ يحتاج متابعة', '🟡'
    elif feature == 'exang' and value == 1:
        status, status_text, status_icon = 'warning', '⚠️ يوجد', '🔴'
    elif feature == 'fbs' and value == 1:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🟡'
    elif feature == 'thal' and value == 3:
        status, status_text, status_icon = 'warning', '⚠️ غير طبيعي', '🟡'
    else:
        status, status_text, status_icon = 'good', '✅ طبيعي', '🟢'

    return {
        'name': info['name'],
        'icon': info['icon'],
        'value': value,
        'display_value': display_value,
        'status': status,
        'status_text': status_text,
        'status_icon': status_icon
    }


def generate_arabic_explanation(probability, feature_analyses):
    """Generate Arabic explanation"""
    level, level_ar, emoji = get_risk_level(probability)
    percent = int(probability * 100)

    # Find concerning features
    concerning = [f for f in feature_analyses if f['status'] == 'warning']
    good = [f for f in feature_analyses if f['status'] == 'good']

    if level == 'high':
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar}"
        detail = f"النتائج تشير إلى خطر {level_ar} للإصابة بأمراض القلب."
        if concerning:
            names = '، '.join([f['name'] for f in concerning[:3]])
            detail += f" العوامل المقلقة: {names} تحتاج إلى متابعة."
    elif level == 'medium':
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar}"
        detail = f"النتائج تشير إلى خطر {level_ar}. بعض العوامل تحتاج إلى تحسين."
    else:
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar} 👍"
        detail = f"أخبار جيدة! النتائج تشير إلى خطر {level_ar}. حافظ على نمط حياتك الصحي."

    return {
        'level': level,
        'percentage': percent,
        'main_message': main_message,
        'detail': detail,
        'recommendations': RECOMMENDATIONS_AR[level][:4]
    }


# -----------------------------
# OCR Functions
# -----------------------------
FIELD_MAPPING = {
    "age": ["age", "عمر", "السن", "العمر"],
    "sex": ["sex", "gender", "الجنس", "نوع"],
    "cp": ["cp", "chest pain", "ألم الصدر", "نوع الألم"],
    "trestbps": ["trestbps", "blood pressure", "ضغط الدم", "bp"],
    "chol": ["chol", "cholesterol", "كوليسترول"],
    "fbs": ["fbs", "fasting blood sugar", "سكر الصائم", "السكر"],
    "restecg": ["restecg", "ecg", "رسم القلب", "تخطيط القلب"],
    "thalach": ["thalach", "heart rate", "معدل ضربات القلب", "النبض"],
    "exang": ["exang", "exercise angina", "ألم بالرياضة", "ذبحة"],
    "oldpeak": ["oldpeak", "st depression", "انخفاض st"],
    "slope": ["slope", "st slope", "ميل st"],
    "ca": ["ca", "major vessels", "الأوعية", "vessels"],
    "thal": ["thal", "thalassemia", "الثلاسيميا"]
}

_ALIAS_LOOKUP = {}
for canonical, aliases in FIELD_MAPPING.items():
    for alias in aliases:
        _ALIAS_LOOKUP[alias.lower()] = canonical


def extract_values_from_ocr(raw_text: str) -> dict:
    extracted = {}
    for line in raw_text.splitlines():
        line = line.strip()
        # Match patterns like "key: value" or "key = value"
        match = re.match(r'^([^:=\d]+)[\s:=]+([\d.]+)', line)
        if match:
            key = match.group(1).strip().lower()
            val = match.group(2).strip()
            if key in _ALIAS_LOOKUP:
                canonical = _ALIAS_LOOKUP[key]
                try:
                    extracted[canonical] = float(val)
                except:
                    pass
    return extracted


def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((100, 100), dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 800:
        scale = 800 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


# -----------------------------
# API Endpoints
# -----------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Main page with HTML interface"""
    return get_html_page()


@app.get("/health")
async def health():
    return {"status": "healthy", "message": "API is working"}


@app.post("/predict")
async def predict(data: PatientData):
    # Build input values
    input_values = []
    for feature in FEATURE_NAMES:
        val = getattr(data, feature)
        if val is None:
            val = DEFAULT_VALUES[feature]
        input_values.append(val)

    # Get prediction
    probability = predict_heart_disease(input_values)

    # Analyze features
    feature_analyses = []
    for i, feature in enumerate(FEATURE_NAMES):
        analysis = analyze_feature_ar(feature, input_values[i])
        feature_analyses.append(analysis)

    # Sort: warnings first
    feature_analyses.sort(key=lambda x: 0 if x['status'] == 'warning' else 1)

    # Generate explanation
    explanation = generate_arabic_explanation(probability, feature_analyses)

    return {
        'probability': probability,
        'risk_percentage': int(probability * 100),
        'prediction': 1 if probability >= 0.5 else 0,
        'explanation': explanation,
        'feature_analyses': feature_analyses,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


@app.post("/ocr-extract")
async def ocr_extract(file: UploadFile = File(...)):
    image_bytes = await file.read()
    processed_img = preprocess_image_for_ocr(image_bytes)

    try:
        # Try Arabic first, then English
        raw_text = pytesseract.image_to_string(processed_img, lang="ara+eng")
        extracted = extract_values_from_ocr(raw_text)
    except Exception as e:
        print(f"OCR error: {e}")
        extracted = {}

    # Fill missing with defaults
    complete_values = {}
    for field in DEFAULT_VALUES:
        complete_values[field] = extracted.get(field, DEFAULT_VALUES[field])

    return {
        "complete_values": complete_values,
        "extracted_values": extracted,
        "fields_found": list(extracted.keys())
    }


# -----------------------------
# HTML Page - Arabic Interface
# -----------------------------
def get_html_page():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>نظام التنبؤ بأمراض القلب - شرح ذكي</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', 'Tahoma', system-ui, sans-serif;
            background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container { max-width: 1400px; margin: 0 auto; }

        /* Header */
        .header {
            text-align: center;
            margin-bottom: 30px;
        }

        .header h1 {
            color: white;
            font-size: 2rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .header p {
            color: #a0c4ff;
            font-size: 0.9rem;
        }

        /* Cards */
        .card {
            background: white;
            border-radius: 20px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.15);
        }

        .card h2 {
            color: #1a202c;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
            font-size: 1.2rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        /* Two columns */
        .two-columns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        /* Form grid */
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 10px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        .form-group label {
            font-weight: 600;
            color: #4a5568;
            font-size: 0.7rem;
            margin-bottom: 4px;
        }

        .form-group input, .form-group select {
            padding: 8px 10px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            font-size: 0.85rem;
        }

        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }

        /* Buttons */
        .btn-predict {
            grid-column: 1 / -1;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 12px;
            font-size: 1rem;
            font-weight: bold;
            cursor: pointer;
            margin-top: 15px;
        }

        .btn-predict:hover { opacity: 0.9; transform: scale(1.01); }

        /* Risk card */
        .risk-card {
            border-radius: 16px;
            padding: 15px;
            margin-bottom: 20px;
            text-align: center;
        }

        .risk-high { background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%); }
        .risk-medium { background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); }
        .risk-low { background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); }

        .risk-percentage {
            font-size: 3rem;
            font-weight: bold;
            margin: 10px 0;
        }

        /* Gauge */
        .gauge-container {
            width: 100%;
            background: #e2e8f0;
            border-radius: 20px;
            height: 25px;
            margin: 15px 0;
            overflow: hidden;
        }

        .gauge-fill {
            height: 100%;
            background: linear-gradient(90deg, #48bb78, #ecc94b, #f56565);
            border-radius: 20px;
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 10px;
            color: white;
            font-weight: bold;
            font-size: 0.7rem;
        }

        /* Features grid */
        .features-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }

        .feature-card {
            background: #f7fafc;
            border-radius: 12px;
            padding: 10px;
            border-right: 4px solid #cbd5e0;
        }

        .feature-card.warning {
            border-right-color: #f56565;
            background: #fff5f5;
        }

        .feature-card.good {
            border-right-color: #48bb78;
            background: #f0fff4;
        }

        .feature-header {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 5px;
        }

        .feature-icon { font-size: 1.2rem; }
        .feature-name { font-weight: bold; color: #2d3748; font-size: 0.85rem; }
        .feature-value { font-size: 1rem; font-weight: 600; margin: 5px 0; }

        .feature-status {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 20px;
            font-size: 0.65rem;
            font-weight: bold;
        }

        .status-warning { background: #fed7d7; color: #c53030; }
        .status-good { background: #c6f6d5; color: #276749; }
        .status-info { background: #bee3f8; color: #2c5282; }

        /* Recommendations */
        .recommendations-list {
            list-style: none;
            padding: 0;
        }

        .recommendations-list li {
            padding: 8px 10px;
            margin: 6px 0;
            background: #f7fafc;
            border-radius: 10px;
            font-size: 0.85rem;
        }

        /* Improvement meter */
        .improvement-meter {
            background: #edf2f7;
            border-radius: 12px;
            padding: 12px;
            margin-top: 15px;
        }

        .improvement-bar {
            height: 6px;
            background: #e2e8f0;
            border-radius: 3px;
            margin: 8px 0;
            overflow: hidden;
        }

        .improvement-fill {
            height: 100%;
            background: #48bb78;
            border-radius: 3px;
            transition: width 0.5s ease;
        }

        /* Upload area */
        .upload-area {
            border: 2px dashed #cbd5e1;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            cursor: pointer;
            background: #f8fafc;
        }

        .upload-area:hover {
            background: #f1f5f9;
            border-color: #667eea;
        }

        #ocr-preview {
            max-width: 100%;
            margin-top: 10px;
            border-radius: 10px;
            display: none;
        }

        .btn-secondary {
            width: 100%;
            padding: 10px;
            background: #48bb78;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            margin-top: 10px;
            font-weight: bold;
        }

        /* Loading */
        .loading { text-align: center; padding: 30px; display: none; }
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid #e2e8f0;
            border-top-color: #667eea;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin: 0 auto 10px;
        }

        @keyframes spin { to { transform: rotate(360deg); } }

        /* Info box */
        .info-box {
            background: #e6f7ff;
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 15px;
            font-size: 0.85rem;
            line-height: 1.5;
        }

        /* Mobile */
        @media (max-width: 768px) {
            .two-columns { grid-template-columns: 1fr; }
            .header h1 { font-size: 1.5rem; }
            .risk-percentage { font-size: 2rem; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>❤️ نظام التنبؤ بأمراض القلب</h1>
        <p>تحليل ذكي مع تفسيرات مبسطة | Smart Predictions with Simple Explanations</p>
    </div>

    <div class="two-columns">
        <!-- Left Column: Input Form -->
        <div class="card">
            <h2>
                <span>📝</span> إدخال بيانات المريض
            </h2>
            <form id="predict-form">
                <div class="form-grid">
                    <div class="form-group">
                        <label>العمر (سنوات)</label>
                        <input type="number" name="age" value="55" step="1">
                    </div>
                    <div class="form-group">
                        <label>الجنس</label>
                        <select name="sex">
                            <option value="1">ذكر</option>
                            <option value="0">أنثى</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>نوع ألم الصدر</label>
                        <select name="cp">
                            <option value="0">0 - ذبحة نموذجية</option>
                            <option value="1" selected>1 - ذبحة غير نموذجية</option>
                            <option value="2">2 - ألم غير ذبحي</option>
                            <option value="3">3 - بدون أعراض</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>ضغط الدم (مم زئبق)</label>
                        <input type="number" name="trestbps" value="130" step="1">
                    </div>
                    <div class="form-group">
                        <label>الكوليسترول (ملجم/دل)</label>
                        <input type="number" name="chol" value="240" step="1">
                    </div>
                    <div class="form-group">
                        <label>سكر الصائم > 120</label>
                        <select name="fbs">
                            <option value="0">لا</option>
                            <option value="1">نعم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>رسم القلب</label>
                        <select name="restecg">
                            <option value="0">0 - طبيعي</option>
                            <option value="1" selected>1 - تشوهات</option>
                            <option value="2">2 - تضخم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>أقصى معدل نبض</label>
                        <input type="number" name="thalach" value="150" step="1">
                    </div>
                    <div class="form-group">
                        <label>ألم الصدر بالرياضة</label>
                        <select name="exang">
                            <option value="0">لا</option>
                            <option value="1">نعم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>انخفاض ST (مم)</label>
                        <input type="number" name="oldpeak" value="1.0" step="0.1">
                    </div>
                    <div class="form-group">
                        <label>ميل ST</label>
                        <select name="slope">
                            <option value="0">0 - صاعد</option>
                            <option value="1" selected>1 - مسطح</option>
                            <option value="2">2 - هابط</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>الأوعية المسدودة (0-4)</label>
                        <input type="number" name="ca" value="0" step="1" min="0" max="4">
                    </div>
                    <div class="form-group">
                        <label>حالة الثلاسيميا</label>
                        <select name="thal">
                            <option value="1">1 - طبيعي</option>
                            <option value="2" selected>2 - عيب ثابت</option>
                            <option value="3">3 - عيب قابل للعكس</option>
                        </select>
                    </div>
                    <button type="submit" class="btn-predict">🔬 تحليل صحتي</button>
                </div>
            </form>

            <!-- OCR Upload -->
            <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid #e2e8f0;">
                <h3 style="font-size: 0.85rem; margin-bottom: 10px;">📷 أو ارفع تقرير طبي</h3>
                <div class="upload-area" onclick="document.getElementById('ocr-file').click()">
                    <label>📁 اضغط لاختيار صورة التقرير</label>
                    <input type="file" id="ocr-file" accept="image/*" style="display:none">
                </div>
                <img id="ocr-preview" alt="معاينة">
                <button class="btn-secondary" id="ocr-btn" disabled>🔍 استخراج البيانات</button>
            </div>
        </div>

        <!-- Right Column: Results -->
        <div class="card">
            <h2>
                <span>📊</span> نتيجة التحليل
            </h2>
            <div id="results-container">
                <div style="text-align: center; color: #718096; padding: 50px 20px;">
                    <div style="font-size: 3rem; margin-bottom: 15px;">❤️</div>
                    <p>أدخل بيانات المريض واضغط "تحليل صحتي"</p>
                    <p style="font-size: 0.75rem; margin-top: 10px;">Enter patient data and click "Analyze My Health"</p>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    // Form submission
    document.getElementById('predict-form').addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = new FormData(e.target);
        const data = {};
        formData.forEach((value, key) => { data[key] = parseFloat(value); });

        // Show loading
        const container = document.getElementById('results-container');
        container.innerHTML = `
            <div class="loading" style="display:block;">
                <div class="spinner"></div>
                <p>جاري تحليل البيانات...</p>
            </div>
        `;

        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();
        displayResults(result);
    });

    function displayResults(result) {
        const container = document.getElementById('results-container');
        const exp = result.explanation;
        const riskClass = exp.level === 'high' ? 'risk-high' : (exp.level === 'medium' ? 'risk-medium' : 'risk-low');

        // Build feature cards
        let featuresHtml = '';
        for (const f of result.feature_analyses) {
            const cardClass = f.status === 'warning' ? 'warning' : (f.status === 'good' ? 'good' : '');
            const statusClass = f.status === 'warning' ? 'status-warning' : (f.status === 'good' ? 'status-good' : 'status-info');

            featuresHtml += `
                <div class="feature-card ${cardClass}">
                    <div class="feature-header">
                        <span class="feature-icon">${f.icon}</span>
                        <span class="feature-name">${f.name}</span>
                    </div>
                    <div class="feature-value">${f.display_value}</div>
                    <span class="feature-status ${statusClass}">${f.status_text}</span>
                </div>
            `;
        }

        // Build recommendations
        let recsHtml = '';
        for (const rec of exp.recommendations) {
            recsHtml += `<li>${rec}</li>`;
        }

        const improvement = 100 - exp.percentage;

        container.innerHTML = `
            <!-- Risk Card -->
            <div class="risk-card ${riskClass}">
                <div class="risk-percentage">${exp.percentage}%</div>
                <div class="gauge-container">
                    <div class="gauge-fill" style="width: ${exp.percentage}%">${exp.percentage}%</div>
                </div>
                <div style="font-size: 1.1rem; font-weight: bold;">${exp.main_message}</div>
                <p style="margin-top: 10px; font-size: 0.85rem;">${exp.detail}</p>
            </div>

            <!-- Understanding box -->
            <div class="info-box">
                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
                    <span style="font-size: 1.2rem;">📖</span>
                    <strong>ماذا تعني هذه النتيجة؟</strong>
                </div>
                <p>${getInterpretation(exp.level, exp.percentage)}</p>
            </div>

            <!-- Recommendations -->
            <div style="margin-bottom: 15px;">
                <h3 style="margin-bottom: 10px; font-size: 1rem;">💡 توصيات</h3>
                <ul class="recommendations-list">${recsHtml}</ul>
            </div>

            <!-- Feature Analysis -->
            <div>
                <h3 style="margin-bottom: 10px; font-size: 1rem;">🔍 تحليل المؤشرات الصحية</h3>
                <div class="features-grid">${featuresHtml}</div>
            </div>

            <!-- Improvement Potential -->
            <div class="improvement-meter">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span>📈 فرصة التحسين</span>
                    <span>${improvement}%</span>
                </div>
                <div class="improvement-bar">
                    <div class="improvement-fill" style="width: ${improvement}%"></div>
                </div>
                <p style="font-size: 0.7rem; margin-top: 8px;">مع تغيير نمط الحياة، يمكن تقليل المخاطر بنسبة تصل إلى ${improvement}%</p>
            </div>
        `;

        container.scrollIntoView({ behavior: 'smooth' });
    }

    function getInterpretation(level, percentage) {
        if (level === 'high') {
            return `نسبة الخطورة ${percentage}% تعني أن ${percentage} من كل 100 شخص لديهم نفس المؤشرات الصحية يعانون من أمراض القلب. الخبر الجيد أن معظم عوامل الخطورة يمكن تحسينها بتغيير نمط الحياة والعلاج المناسب.`;
        } else if (level === 'medium') {
            return `نسبة الخطورة ${percentage}% تعتبر متوسطة. هناك فرصة للتحسين من خلال اتباع نمط حياة صحي ومتابعة الطبيب.`;
        } else {
            return `نسبة الخطورة ${percentage}% منخفضة - هذا ممتاز! استمر في الحفاظ على عاداتك الصحية وقم بفحوصات دورية.`;
        }
    }

    // OCR handling
    const fileInput = document.getElementById('ocr-file');
    const preview = document.getElementById('ocr-preview');
    const ocrBtn = document.getElementById('ocr-btn');

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            preview.src = ev.target.result;
            preview.style.display = 'block';
            ocrBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    });

    ocrBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) return;

        ocrBtn.disabled = true;
        ocrBtn.textContent = 'جاري المعالجة...';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/ocr-extract', { method: 'POST', body: formData });
            const data = await response.json();

            for (const [field, value] of Object.entries(data.complete_values)) {
                const input = document.querySelector(`[name="${field}"]`);
                if (input) input.value = value;
            }

            alert('✅ تم استخراج البيانات بنجاح! اضغط "تحليل صحتي" لعرض النتيجة.');
        } catch (err) {
            alert('خطأ: ' + err.message);
        } finally {
            ocrBtn.disabled = false;
            ocrBtn.textContent = '🔍 استخراج البيانات';
        }
    });
</script>
</body>
</html>
    """


# -----------------------------
# Run the app
# -----------------------------
if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print("🚀 نظام التنبؤ بأمراض القلب - Heart Disease Predictor")
    print("=" * 60)
    print(f"📍 الخادم يعمل على: http://localhost:8000")
    print(f"📍 Server running at: http://localhost:8000")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)













