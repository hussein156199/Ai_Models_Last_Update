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
from typing import Optional

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Breast Cancer Predictor")

# -----------------------------
# Load model
# -----------------------------
model = joblib.load("models/cancer_model.sav")

# -----------------------------
# Feature names EXACTLY as the model expects them (with spaces)
# Based on the error: model expects "concave points_mean" with a space
# -----------------------------
FEATURE_NAMES = [
    'radius_mean',  # no space
    'area_mean',  # no space
    'compactness_mean',  # no space
    'concavity_mean',  # no space
    'concave points_mean',  # HAS SPACE - this is what the model expects!
    'area_worst',  # no space
    'compactness_worst',  # no space
    'concavity_worst',  # no space
    'area_se',  # no space
    'fractal_dimension_se',  # no space
    'symmetry_worst',  # no space
    'fractal_dimension_worst'  # no space
]


# -----------------------------
# Input schema - using Python-friendly names (with underscores)
# These will be mapped to model's feature names
# -----------------------------
class PatientData(BaseModel):
    radius_mean: Optional[float] = None
    area_mean: Optional[float] = None
    compactness_mean: Optional[float] = None
    concavity_mean: Optional[float] = None
    concave_points_mean: Optional[float] = None  # user sends underscore version
    area_worst: Optional[float] = None
    compactness_worst: Optional[float] = None
    concavity_worst: Optional[float] = None
    area_se: Optional[float] = None
    fractal_dimension_se: Optional[float] = None
    symmetry_worst: Optional[float] = None
    fractal_dimension_worst: Optional[float] = None


# -----------------------------
# Default values (same order as FEATURE_NAMES)
# -----------------------------
DEFAULT_VALUES = {
    'radius_mean': 13.37,
    'area_mean': 551.1,
    'compactness_mean': 0.1043,
    'concavity_mean': 0.0889,
    'concave points_mean': 0.0489,  # Note: uses space for model
    'area_worst': 880.4,
    'compactness_worst': 0.2543,
    'concavity_worst': 0.2722,
    'area_se': 24.55,
    'fractal_dimension_se': 0.003062,
    'symmetry_worst': 0.2902,
    'fractal_dimension_worst': 0.08395,
}

# Mapping from user-friendly names (underscore) to model names (space)
USER_TO_MODEL_MAP = {
    'radius_mean': 'radius_mean',
    'area_mean': 'area_mean',
    'compactness_mean': 'compactness_mean',
    'concavity_mean': 'concavity_mean',
    'concave_points_mean': 'concave points_mean',  # underscore -> space
    'area_worst': 'area_worst',
    'compactness_worst': 'compactness_worst',
    'concavity_worst': 'concavity_worst',
    'area_se': 'area_se',
    'fractal_dimension_se': 'fractal_dimension_se',
    'symmetry_worst': 'symmetry_worst',
    'fractal_dimension_worst': 'fractal_dimension_worst',
}

# -----------------------------
# Field mapping for OCR
# -----------------------------
FIELD_MAPPING = {
    "radius_mean": ["radius mean", "mean radius", "radius", "average radius"],
    "area_mean": ["area mean", "mean area", "average area", "area"],
    "compactness_mean": ["compactness mean", "mean compactness", "compactness"],
    "concavity_mean": ["concavity mean", "mean concavity", "concavity"],
    "concave points_mean": ["concave points mean", "mean concave points", "concave points"],
    "area_worst": ["area worst", "worst area", "largest area", "maximum area"],
    "compactness_worst": ["compactness worst", "worst compactness", "maximum compactness"],
    "concavity_worst": ["concavity worst", "worst concavity", "maximum concavity"],
    "area_se": ["area se", "area standard error", "se area"],
    "fractal_dimension_se": ["fractal dimension se", "se fractal dimension"],
    "symmetry_worst": ["symmetry worst", "worst symmetry", "maximum symmetry"],
    "fractal_dimension_worst": ["fractal dimension worst", "worst fractal dimension"],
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


# -----------------------------
# HTML Page
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Breast Cancer Predictor</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            margin: 0;
            padding: 20px;
            min-height: 100vh;
        }
        h1 {
            text-align: center;
            color: white;
            font-size: 32px;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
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
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
        .upload-area {
            border: 3px dashed #764ba2;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            background: #f8f9ff;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #f0f2ff;
            transform: scale(1.02);
        }
        .upload-area input[type=file] { display: none; }
        .upload-area label {
            cursor: pointer;
            font-size: 18px;
            color: #764ba2;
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
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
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
            background: #48bb78;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
        }
        .btn-secondary:hover { background: #38a169; }
        .spinner { display: none; text-align: center; margin-top: 20px; color: #764ba2; }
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
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }
        .result-item {
            padding: 8px 12px;
            background: white;
            border-radius: 8px;
            border-left: 4px solid #48bb78;
        }
        .result-item span { font-weight: bold; color: #2d3748; }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 20px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .form-group label {
            font-weight: bold;
            color: #4a5568;
            font-size: 14px;
        }
        .form-group input {
            padding: 10px 15px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            font-size: 14px;
            transition: all 0.3s;
        }
        .form-group input:focus {
            border-color: #667eea;
            outline: none;
            box-shadow: 0 0 0 3px rgba(102,126,234,0.1);
        }
        .submit-btn {
            grid-column: 1 / -1;
            padding: 15px;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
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
        .result-malignant {
            background: linear-gradient(135deg, #fee 0%, #fdd 100%);
            color: #c0392b;
            border: 2px solid #e74c3c;
        }
        .result-benign {
            background: linear-gradient(135deg, #e8f8f5 0%, #d5f4e6 100%);
            color: #27ae60;
            border: 2px solid #27ae60;
        }
        .result-box h3 { margin: 0 0 10px 0; font-size: 24px; }
        .result-box p { margin: 0; font-size: 18px; }
        .info-text {
            font-size: 13px;
            color: #718096;
            margin-top: 15px;
            text-align: center;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>🎗️ Breast Cancer Prediction System</h1>

    <div class="card">
        <h2>📷 Option 1: Upload Medical Report (OCR)</h2>
        <div class="upload-area" onclick="document.getElementById('ocr-file-input').click()">
            <label>📁 Click to select pathology report image (JPG, PNG)</label>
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

    <div class="card">
        <h2>📝 Option 2: Manual Data Entry</h2>
        <form id="patient-form">
            <div class="form-grid">
                <div class="form-group">
                    <label>Radius Mean (متوسط نصف القطر)</label>
                    <input type="number" step="0.01" name="radius_mean" value="13.37" placeholder="e.g., 13.37">
                </div>
                <div class="form-group">
                    <label>Area Mean (متوسط المساحة)</label>
                    <input type="number" step="0.01" name="area_mean" value="551.1" placeholder="e.g., 551.1">
                </div>
                <div class="form-group">
                    <label>Compactness Mean (متوسط التماسك)</label>
                    <input type="number" step="0.0001" name="compactness_mean" value="0.1043" placeholder="e.g., 0.1043">
                </div>
                <div class="form-group">
                    <label>Concavity Mean (متوسط التقعر)</label>
                    <input type="number" step="0.0001" name="concavity_mean" value="0.0889" placeholder="e.g., 0.0889">
                </div>
                <div class="form-group">
                    <label>Concave Points Mean (متوسط نقاط التقعر)</label>
                    <input type="number" step="0.0001" name="concave_points_mean" value="0.0489" placeholder="e.g., 0.0489">
                </div>
                <div class="form-group">
                    <label>Area Worst (أكبر مساحة)</label>
                    <input type="number" step="0.01" name="area_worst" value="880.4" placeholder="e.g., 880.4">
                </div>
                <div class="form-group">
                    <label>Compactness Worst (أسوأ تماسك)</label>
                    <input type="number" step="0.0001" name="compactness_worst" value="0.2543" placeholder="e.g., 0.2543">
                </div>
                <div class="form-group">
                    <label>Concavity Worst (أسوأ تقعر)</label>
                    <input type="number" step="0.0001" name="concavity_worst" value="0.2722" placeholder="e.g., 0.2722">
                </div>
                <div class="form-group">
                    <label>Area SE (الخطأ المعياري للمساحة)</label>
                    <input type="number" step="0.01" name="area_se" value="24.55" placeholder="e.g., 24.55">
                </div>
                <div class="form-group">
                    <label>Fractal Dimension SE</label>
                    <input type="number" step="0.000001" name="fractal_dimension_se" value="0.003062" placeholder="e.g., 0.003062">
                </div>
                <div class="form-group">
                    <label>Symmetry Worst (أسوأ تناظر)</label>
                    <input type="number" step="0.0001" name="symmetry_worst" value="0.2902" placeholder="e.g., 0.2902">
                </div>
                <div class="form-group">
                    <label>Fractal Dimension Worst</label>
                    <input type="number" step="0.00001" name="fractal_dimension_worst" value="0.08395" placeholder="e.g., 0.08395">
                </div>
                <button type="submit" class="submit-btn">🔬 Predict Diagnosis</button>
            </div>
        </form>
        <div class="result-box" id="result-box"></div>
        <div class="info-text">💡 The model uses 12 features extracted from breast mass images. Results should be confirmed by medical professionals.</div>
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
        "radius_mean", "area_mean", "compactness_mean", "concavity_mean",
        "concave_points_mean", "area_worst", "compactness_worst",
        "concavity_worst", "area_se", "fractal_dimension_se",
        "symmetry_worst", "fractal_dimension_worst"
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
                item.innerHTML = `<span>${field}:</span> ${val} ${isFound ? '✅' : '⚠️ default'}`;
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
                if (el) el.value = ocrExtracted[field];
            }
        });
        alert('Form filled with extracted values! Click Predict to see the result.');
        form.scrollIntoView({ behavior: 'smooth' });
    });

    document.getElementById('patient-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        const formData = new FormData(e.target);
        const data = {};
        formData.forEach((value, key) => { data[key] = parseFloat(value); });

        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const json = await response.json();

        const resultBox = document.getElementById('result-box');
        resultBox.style.display = 'block';
        if (json.prediction === 1) {
            resultBox.className = 'result-box result-malignant';
            resultBox.innerHTML = '<h3>🔴 Malignant (خبيث)</h3><p>' + json.meaning + '</p><p style="font-size:14px;margin-top:10px;">⚠️ Immediate medical consultation recommended</p>';
        } else {
            resultBox.className = 'result-box result-benign';
            resultBox.innerHTML = '<h3>🟢 Benign (حميد)</h3><p>' + json.meaning + '</p><p style="font-size:14px;margin-top:10px;">✓ Regular monitoring recommended</p>';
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
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # OCR configuration
    configs = ["--psm 6", "--psm 4"]
    best_extracted = {}
    best_count = 0

    for cfg in configs:
        try:
            raw_text = pytesseract.image_to_string(gray, config=cfg, lang="eng")
            extracted = extract_values_from_ocr(raw_text)
            if len(extracted) > best_count:
                best_count = len(extracted)
                best_extracted = extracted
        except Exception as e:
            print(f"OCR error: {e}")

    complete_values = {}
    found_fields = []
    defaulted_fields = []

    # Map extracted values to user-friendly field names
    for user_field, model_field in USER_TO_MODEL_MAP.items():
        if model_field in best_extracted and best_extracted[model_field] is not None:
            complete_values[user_field] = best_extracted[model_field]
            found_fields.append(user_field)
        else:
            complete_values[user_field] = DEFAULT_VALUES[model_field]
            defaulted_fields.append(user_field)

    return {
        "complete_values": complete_values,
        "extracted_values": {k: best_extracted.get(v) for k, v in USER_TO_MODEL_MAP.items()},
        "fields_found": found_fields,
        "fields_defaulted": defaulted_fields,
        "default_values_used": {f: DEFAULT_VALUES[USER_TO_MODEL_MAP[f]] for f in defaulted_fields},
    }


# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: PatientData):
    input_dict = data.dict()

    # Build input values in the exact format the model expects
    input_values = []
    for feature in FEATURE_NAMES:
        # Find which user field maps to this model feature
        user_field = None
        for uf, mf in USER_TO_MODEL_MAP.items():
            if mf == feature:
                user_field = uf
                break

        if user_field and user_field in input_dict and input_dict[user_field] is not None:
            input_values.append(input_dict[user_field])
        else:
            # Use default value
            input_values.append(DEFAULT_VALUES[feature])

    # Create DataFrame with exact feature names the model expects
    input_df = pd.DataFrame([input_values], columns=FEATURE_NAMES)

    # Make prediction
    result = model.predict(input_df)
    pred = int(result[0])

    if pred == 0:
        meaning = "The patient does NOT have breast cancer (Benign tumor)"
    else:
        meaning = "The patient HAS breast cancer (Malignant tumor)"

    return {
        "prediction": pred,
        "meaning": meaning,
    }