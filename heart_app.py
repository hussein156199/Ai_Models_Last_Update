from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import re
import cv2
import numpy as np
import pytesseract
from difflib import SequenceMatcher
from typing import Optional, List, Dict

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Heart Disease Predictor")

# -----------------------------
# Load model
# -----------------------------
# Make sure your heart_model.sav is in the "models" folder
model = joblib.load("models/heart_model.sav")

# -----------------------------
# Print model info on startup
# -----------------------------
print("=" * 60)
print("HEART DISEASE MODEL INFO:")
print("=" * 60)
print(f"Model type: {type(model)}")

# Try to get expected feature names
try:
    expected_features = list(model.feature_names_in_)
    print(f"Expected features from model: {expected_features}")
except AttributeError:
    expected_features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                         'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    print(f"Using default feature names: {expected_features}")

print("=" * 60)

# -----------------------------
# Feature names EXACTLY as the model expects
# -----------------------------
FEATURE_NAMES = [
    'age',  # Age in years
    'sex',  # Sex (1 = male; 0 = female)
    'cp',  # Chest pain type (0-3)
    'trestbps',  # Resting blood pressure (mm Hg)
    'chol',  # Serum cholesterol (mg/dl)
    'fbs',  # Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
    'restecg',  # Resting electrocardiographic results (0-2)
    'thalach',  # Maximum heart rate achieved
    'exang',  # Exercise induced angina (1 = yes; 0 = no)
    'oldpeak',  # ST depression induced by exercise relative to rest
    'slope',  # The slope of the peak exercise ST segment (0-2)
    'ca',  # Number of major vessels (0-4) colored by fluoroscopy
    'thal'  # Thalassemia (1-3)
]


# -----------------------------
# Input schema
# -----------------------------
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
# Default (median) values from the heart disease dataset
# Based on analysis of your heart_disease_data.csv
# -----------------------------
DEFAULT_VALUES = {
    'age': 55.0,
    'sex': 1.0,
    'cp': 1.0,
    'trestbps': 130.0,
    'chol': 240.0,
    'fbs': 0.0,
    'restecg': 1.0,
    'thalach': 150.0,
    'exang': 0.0,
    'oldpeak': 1.0,
    'slope': 1.0,
    'ca': 0.0,
    'thal': 2.0
}

# -----------------------------
# Field mapping for OCR (Arabic + English)
# -----------------------------
FIELD_MAPPING = {
    "age": [
        "age", "age (years)", "patient age", "years", "age in years",
        "عمر", "السن", "العمر", "عمر المريض",
    ],
    "sex": [
        "sex", "gender", "male", "female",
        "الجنس", "ذكر", "أنثى", "النوع",
    ],
    "cp": [
        "cp", "chest pain", "chest pain type", "pain type",
        "نوع ألم الصدر", "ألم الصدر",
    ],
    "trestbps": [
        "trestbps", "blood pressure", "resting bp", "resting blood pressure", "bp",
        "ضغط الدم", "ضغط الدم أثناء الراحة", "الضغط الانقباضي", "ضغط الدم الانبساطي",
    ],
    "chol": [
        "chol", "cholesterol", "serum cholesterol", "total cholesterol",
        "كوليسترول", "الكوليسترول", "نسبة الكوليسترول",
    ],
    "fbs": [
        "fbs", "fasting blood sugar", "blood sugar", "sugar", "fbs > 120",
        "سكر الصائم", "نسبة السكر في الدم", "سكر الدم",
    ],
    "restecg": [
        "restecg", "ecg", "ekg", "resting ecg", "electrocardiographic",
        "رسم القلب", "تخطيط القلب", "الرسم الكهربائي للقلب",
    ],
    "thalach": [
        "thalach", "heart rate", "maximum heart rate", "max hr", "thalach heart rate",
        "معدل ضربات القلب", "أقصى معدل لضربات القلب", "سرعة القلب",
    ],
    "exang": [
        "exang", "exercise angina", "angina induced", "exercise induced angina",
        "ذبحة صدرية", "آلام الصدر", "ألم الصدر أثناء الرياضة",
    ],
    "oldpeak": [
        "oldpeak", "st depression", "oldpeak st", "st segment depression",
        "انخفاض st", "قطعة st",
    ],
    "slope": [
        "slope", "st slope", "slope of st segment",
        "ميل st", "منحدر st",
    ],
    "ca": [
        "ca", "major vessels", "vessels", "number of vessels",
        "الأوعية الدموية", "عدد الأوعية", "الأوعية الرئيسية",
    ],
    "thal": [
        "thal", "thalassemia", "thal blood disorder",
        "الثلاسيميا", "اضطراب الدم", "الثالع",
    ],
}

# Build lookup dictionary
_ALIAS_LOOKUP = {}
for canonical, aliases in FIELD_MAPPING.items():
    for alias in aliases:
        _ALIAS_LOOKUP[alias.lower().strip()] = canonical
    _ALIAS_LOOKUP[canonical.lower().strip()] = canonical


def normalize_key(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'[:\-_/\\]+', ' ', text)
    text = re.sub(r'\.+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()


def map_field(raw_key: str) -> Optional[str]:
    raw_norm = normalize_key(raw_key)
    if raw_norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[raw_norm]
    for alias, canonical in _ALIAS_LOOKUP.items():
        if normalize_key(alias) == raw_norm:
            return canonical
    return None


def parse_value(raw_val: str) -> Optional[float]:
    raw_val = raw_val.strip()
    cleaned = re.sub(r'[^\d.\-]', '', raw_val)
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_values_from_ocr(raw_text: str) -> dict:
    extracted = {}
    lines = raw_text.splitlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        match = re.match(r'^(.+?)[\s:=]+([0-9.]+)\s*$', line)
        if not match:
            continue
        raw_key = match.group(1).strip()
        raw_val = match.group(2).strip()
        canonical = map_field(raw_key)
        if canonical:
            val = parse_value(raw_val)
            if val is not None and canonical not in extracted:
                extracted[canonical] = val
    return extracted


def fill_missing_with_defaults(extracted: dict):
    complete = {}
    found = []
    defaulted = []
    for field in DEFAULT_VALUES:
        if field in extracted and extracted[field] is not None:
            complete[field] = extracted[field]
            found.append(field)
        else:
            complete[field] = DEFAULT_VALUES[field]
            defaulted.append(field)
    return complete, found, defaulted


def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hh, ww = gray.shape
    if ww < 1000:
        scale = 1000 / ww
        gray = cv2.resize(gray, (int(ww * scale), int(hh * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return thresh


def predict_heart_disease(input_df: pd.DataFrame) -> tuple:
    """Make prediction and return result with probability"""
    result = model.predict(input_df)
    pred = int(result[0])

    try:
        proba = model.predict_proba(input_df)[0]
        probability = float(proba[1])  # Probability of having heart disease
    except:
        probability = None

    return pred, probability


# -----------------------------
# HTML Page
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Heart Disease Predictor - التنبؤ بأمراض القلب</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
            margin: 0;
            padding: 20px;
            min-height: 100vh;
        }
        h1 {
            text-align: center;
            color: white;
            font-size: 32px;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        .subtitle {
            text-align: center;
            color: rgba(255,255,255,0.9);
            margin-bottom: 30px;
            font-size: 18px;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        .card {
            background: white;
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        .card h2 {
            margin-top: 0;
            color: #e74c3c;
            border-bottom: 3px solid #e74c3c;
            padding-bottom: 10px;
        }
        .upload-area {
            border: 3px dashed #c0392b;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            background: #fff5f5;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #ffe0e0;
            transform: scale(1.02);
        }
        .upload-area input[type=file] { display: none; }
        .upload-area label {
            cursor: pointer;
            font-size: 18px;
            color: #c0392b;
            font-weight: bold;
        }
        #ocr-preview {
            margin-top: 20px;
            max-width: 100%;
            max-height: 300px;
            border-radius: 10px;
            display: none;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }
        .btn-primary {
            margin-top: 20px;
            width: 100%;
            padding: 14px;
            background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: transform 0.2s;
        }
        .btn-primary:hover { transform: translateY(-2px); }
        .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
        .btn-secondary {
            margin-top: 15px;
            width: 100%;
            padding: 12px;
            background: #3498db;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
        }
        .btn-secondary:hover { background: #2980b9; }
        .btn-success {
            background: #27ae60;
        }
        .btn-success:hover { background: #229954; }
        .spinner { display: none; text-align: center; margin-top: 20px; color: #e74c3c; }
        .ocr-result-box {
            margin-top: 25px;
            padding: 20px;
            background: #f7fafc;
            border-radius: 15px;
            border: 1px solid #e2e8f0;
            display: none;
        }
        .result-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 10px;
            margin-top: 15px;
            max-height: 300px;
            overflow-y: auto;
        }
        .result-item {
            padding: 8px 12px;
            background: white;
            border-radius: 8px;
            border-right: 4px solid #27ae60;
            font-size: 13px;
        }
        .result-item span { font-weight: bold; color: #2d3748; }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 15px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
            gap: 5px;
        }
        .form-group label {
            font-weight: bold;
            color: #4a5568;
            font-size: 13px;
        }
        .form-group label small {
            font-weight: normal;
            color: #718096;
            font-size: 11px;
        }
        .form-group input, .form-group select {
            padding: 10px 12px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            font-size: 14px;
            transition: all 0.3s;
            direction: ltr;
        }
        .form-group input:focus, .form-group select:focus {
            border-color: #e74c3c;
            outline: none;
            box-shadow: 0 0 0 3px rgba(231,76,60,0.1);
        }
        .submit-btn {
            grid-column: 1 / -1;
            padding: 15px;
            background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 18px;
            font-weight: bold;
            margin-top: 10px;
        }
        .submit-btn:hover { transform: translateY(-2px); }
        .result-box {
            display: none;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            margin-top: 20px;
            animation: fadeIn 0.5s;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-disease {
            background: linear-gradient(135deg, #fee 0%, #fdd 100%);
            color: #c0392b;
            border: 2px solid #e74c3c;
        }
        .result-no-disease {
            background: linear-gradient(135deg, #e8f8f5 0%, #d5f4e6 100%);
            color: #27ae60;
            border: 2px solid #27ae60;
        }
        .result-box h3 { margin: 0 0 10px 0; font-size: 28px; }
        .result-box p { margin: 10px 0; font-size: 18px; }
        .probability-bar {
            width: 100%;
            background: #e0e0e0;
            border-radius: 10px;
            margin-top: 15px;
            overflow: hidden;
        }
        .probability-fill {
            background: #e74c3c;
            height: 25px;
            border-radius: 10px;
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 10px;
            color: white;
            font-size: 12px;
            font-weight: bold;
        }
        .info-text {
            font-size: 13px;
            color: #718096;
            margin-top: 15px;
            text-align: center;
        }
        .warning-box {
            background: #fff3cd;
            border: 1px solid #ffc107;
            border-radius: 10px;
            padding: 10px;
            margin-top: 15px;
            font-size: 12px;
            color: #856404;
        }
        .field-desc {
            font-size: 11px;
            color: #95a5a6;
            margin-top: 3px;
        }
        .two-columns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        @media (max-width: 768px) {
            .two-columns { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
<div class="container">
    <h1>❤️ Heart Disease Prediction System</h1>
    <div class="subtitle">نظام التنبؤ بأمراض القلب</div>

    <div class="two-columns">
        <!-- Left Column: OCR Upload -->
        <div class="card">
            <h2>📷 Upload Medical Report (OCR)</h2>
            <div class="upload-area" onclick="document.getElementById('ocr-file-input').click()">
                <label>📁 Click to select medical report image (JPG, PNG)</label>
                <input type="file" id="ocr-file-input" accept="image/*">
            </div>
            <img id="ocr-preview" alt="Preview">
            <button class="btn-primary" id="ocr-btn" disabled>🔍 Extract Features with AI</button>
            <div class="spinner" id="ocr-spinner">⏳ Processing image using OCR technology...</div>

            <div class="ocr-result-box" id="ocr-result">
                <h3>📊 Extracted Values:</h3>
                <div id="ocr-results" class="result-grid"></div>
                <button class="btn-secondary" id="fill-form-btn">✏️ Use These Values for Prediction</button>
            </div>
        </div>

        <!-- Right Column: Manual Entry -->
        <div class="card">
            <h2>📝 Manual Data Entry</h2>
            <form id="patient-form">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Age (العمر) <small>years</small></label>
                        <input type="number" step="1" name="age" value="55" placeholder="e.g., 55">
                    </div>
                    <div class="form-group">
                        <label>Sex (الجنس) <small>1=male, 0=female</small></label>
                        <select name="sex">
                            <option value="1">Male (ذكر)</option>
                            <option value="0">Female (أنثى)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>CP - Chest Pain Type <small>نوع ألم الصدر</small></label>
                        <select name="cp">
                            <option value="0">0 - Typical angina</option>
                            <option value="1" selected>1 - Atypical angina</option>
                            <option value="2">2 - Non-anginal pain</option>
                            <option value="3">3 - Asymptomatic</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Resting BP (ضغط الدم) <small>mm Hg</small></label>
                        <input type="number" step="1" name="trestbps" value="130" placeholder="e.g., 130">
                    </div>
                    <div class="form-group">
                        <label>Cholesterol (الكوليسترول) <small>mg/dl</small></label>
                        <input type="number" step="1" name="chol" value="240" placeholder="e.g., 240">
                    </div>
                    <div class="form-group">
                        <label>FBS (سكر الصائم) <small>1 if >120 mg/dl</small></label>
                        <select name="fbs">
                            <option value="0" selected>0 - <= 120 mg/dl</option>
                            <option value="1">1 - > 120 mg/dl</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Resting ECG (رسم القلب) <small>0-2</small></label>
                        <select name="restecg">
                            <option value="0">0 - Normal</option>
                            <option value="1" selected>1 - ST-T abnormality</option>
                            <option value="2">2 - Left ventricular hypertrophy</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Max Heart Rate (أقصى معدل للقلب) <small>bpm</small></label>
                        <input type="number" step="1" name="thalach" value="150" placeholder="e.g., 150">
                    </div>
                    <div class="form-group">
                        <label>Exercise Angina (ألم الصدر بالرياضة)</label>
                        <select name="exang">
                            <option value="0" selected>0 - No</option>
                            <option value="1">1 - Yes</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Oldpeak (انخفاض ST)</label>
                        <input type="number" step="0.1" name="oldpeak" value="1.0" placeholder="e.g., 1.0">
                    </div>
                    <div class="form-group">
                        <label>Slope (ميل ST) <small>0-2</small></label>
                        <select name="slope">
                            <option value="0">0 - Upsloping</option>
                            <option value="1" selected>1 - Flat</option>
                            <option value="2">2 - Downsloping</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>CA - Major Vessels (الأوعية الرئيسية) <small>0-4</small></label>
                        <input type="number" step="1" name="ca" value="0" placeholder="e.g., 0">
                    </div>
                    <div class="form-group">
                        <label>Thal (الثالع) <small>1-3</small></label>
                        <select name="thal">
                            <option value="1">1 - Normal</option>
                            <option value="2" selected>2 - Fixed defect</option>
                            <option value="3">3 - Reversible defect</option>
                        </select>
                    </div>
                    <button type="submit" class="submit-btn">🔬 Predict Heart Disease</button>
                </div>
            </form>
            <div class="result-box" id="result-box"></div>
            <div class="info-text">💡 The model uses 13 medical features. Results should be confirmed by medical professionals.</div>
        </div>
    </div>
</div>

<script>
    let ocrExtracted = {};
    const fileInput = document.getElementById('ocr-file-input');
    const ocrPreview = document.getElementById('ocr-preview');
    const ocrBtn = document.getElementById('ocr-btn');
    const ocrResultDiv = document.getElementById('ocr-result');
    const ocrResults = document.getElementById('ocr-results');
    const fillFormBtn = document.getElementById('fill-form-btn');
    const ocrSpinner = document.getElementById('ocr-spinner');

    const userFields = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ];

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            ocrPreview.src = ev.target.result;
            ocrPreview.style.display = 'block';
            ocrBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    });

    ocrBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) return;
        ocrBtn.disabled = true;
        ocrSpinner.style.display = 'block';
        ocrResultDiv.style.display = 'none';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/ocr-extract', { method: 'POST', body: formData });
            const json = await response.json();
            ocrExtracted = json.complete_values || {};

            ocrResults.innerHTML = '';
            userFields.forEach(field => {
                const isFound = json.fields_found.includes(field);
                const val = isFound ? json.extracted_values[field] : json.default_values_used[field];
                const item = document.createElement('div');
                item.className = 'result-item';
                let fieldName = field;
                if (field === 'cp') fieldName = 'Chest Pain Type';
                if (field === 'fbs') fieldName = 'Fasting Blood Sugar';
                if (field === 'exang') fieldName = 'Exercise Angina';
                if (field === 'ca') fieldName = 'Major Vessels';
                if (field === 'thal') fieldName = 'Thalassemia';
                item.innerHTML = `<span>${fieldName}:</span> ${val} ${isFound ? '✅' : '⚠️ default'}`;
                ocrResults.appendChild(item);
            });
            ocrResultDiv.style.display = 'block';
        } catch (err) {
            alert('Error: ' + err.message);
        } finally {
            ocrBtn.disabled = false;
            ocrSpinner.style.display = 'none';
        }
    });

    fillFormBtn.addEventListener('click', () => {
        const form = document.getElementById('patient-form');
        userFields.forEach(field => {
            if (ocrExtracted[field] !== undefined && ocrExtracted[field] !== null) {
                const el = form.querySelector(`[name="${field}"]`);
                if (el) {
                    el.value = ocrExtracted[field];
                }
            }
        });
        alert('Form filled with extracted values! Click Predict to see the result.');
        document.querySelector('.card:last-child').scrollIntoView({ behavior: 'smooth' });
    });

    document.getElementById('patient-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        const formData = new FormData(e.target);
        const data = {};
        formData.forEach((value, key) => { 
            data[key] = parseFloat(value); 
        });

        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const json = await response.json();

        const resultBox = document.getElementById('result-box');
        resultBox.style.display = 'block';

        let probabilityHtml = '';
        if (json.probability !== null) {
            const percent = (json.probability * 100).toFixed(1);
            probabilityHtml = `
                <div class="probability-bar">
                    <div class="probability-fill" style="width: ${percent}%">${percent}%</div>
                </div>
                <p style="font-size:14px;margin-top:10px;">Risk probability: ${percent}%</p>
            `;
        }

        if (json.prediction === 1) {
            resultBox.className = 'result-box result-disease';
            resultBox.innerHTML = `
                <h3>❤️‍🩹 High Risk of Heart Disease</h3>
                <p>${json.meaning}</p>
                ${probabilityHtml}
                <div class="warning-box">
                    ⚠️ Please consult a cardiologist for further evaluation and recommended tests.
                </div>
            `;
        } else {
            resultBox.className = 'result-box result-no-disease';
            resultBox.innerHTML = `
                <h3>💚 Low Risk of Heart Disease</h3>
                <p>${json.meaning}</p>
                ${probabilityHtml}
                <div class="warning-box">
                    ✓ Maintain a healthy lifestyle with regular exercise and balanced diet.
                </div>
            `;
        }
        resultBox.scrollIntoView({ behavior: 'smooth' });
    });
</script>
</body>
</html>
    """


# -----------------------------
# OCR Extract endpoint
# -----------------------------
@app.post("/ocr-extract")
async def ocr_extract(file: UploadFile = File(...)):
    image_bytes = await file.read()
    processed_img = preprocess_image_for_ocr(image_bytes)

    configs = ["--psm 6", "--psm 4", "--psm 11"]
    best_extracted = {}
    best_count = 0

    for cfg in configs:
        try:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg, lang="eng+ara")
        except Exception:
            raw_text = pytesseract.image_to_string(processed_img, config=cfg)

        extracted = extract_values_from_ocr(raw_text)
        if len(extracted) > best_count:
            best_count = len(extracted)
            best_extracted = extracted

    complete_values, found_fields, defaulted_fields = fill_missing_with_defaults(best_extracted)

    return {
        "complete_values": complete_values,
        "extracted_values": best_extracted,
        "fields_found": found_fields,
        "fields_defaulted": defaulted_fields,
        "default_values_used": {f: DEFAULT_VALUES[f] for f in defaulted_fields},
    }


# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: PatientData):
    input_dict = data.dict()

    # Build input values in the exact order the model expects
    input_values = []
    for feature in FEATURE_NAMES:
        val = input_dict.get(feature)
        if val is None:
            val = DEFAULT_VALUES[feature]
        input_values.append(val)

    # Create DataFrame with correct column names
    input_df = pd.DataFrame([input_values], columns=FEATURE_NAMES)

    # Debug print
    print(f"Input values: {input_values}")
    print(f"Feature names: {FEATURE_NAMES}")

    # Make prediction
    result = model.predict(input_df)
    pred = int(result[0])

    # Get probability if available
    try:
        proba = model.predict_proba(input_df)[0]
        probability = float(proba[1])  # Probability of having heart disease
        prob_debug = {"class_0": float(proba[0]), "class_1": float(proba[1])}
    except:
        probability = None
        prob_debug = None

    if pred == 0:
        meaning = "The person does NOT have heart disease (Low risk)"
    else:
        meaning = "The person HAS heart disease (High risk - please consult a doctor)"

    return {
        "prediction": pred,
        "meaning": meaning,
        "probability": probability,
        "probability_details": prob_debug,
    }
