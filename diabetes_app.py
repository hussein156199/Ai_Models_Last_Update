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
app = FastAPI(title="Diabetes Predictor")

# -----------------------------
# Load model
# -----------------------------
model = joblib.load("models/diabetes_model.sav")

# -----------------------------
# Print model info on startup
# -----------------------------
print("=" * 60)
print("DIABETES MODEL INFO:")
print("=" * 60)
print(f"Model type: {type(model)}")

# Try to get expected feature names
try:
    expected_features = list(model.feature_names_in_)
    print(f"Expected features from model: {expected_features}")
except AttributeError:
    # Use the feature names from the prediction function
    expected_features = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                         'insulin', 'bmi', 'diabetes_pedigree_function', 'age']
    print(f"Using default feature names: {expected_features}")

print("=" * 60)

# -----------------------------
# Feature names EXACTLY as the model expects
# -----------------------------
FEATURE_NAMES = [
    'pregnancies',
    'glucose',
    'blood_pressure',
    'skin_thickness',
    'insulin',
    'bmi',
    'diabetes_pedigree_function',
    'age'
]

# -----------------------------
# Input schema
# -----------------------------
class PatientData(BaseModel):
    pregnancies: Optional[float] = None
    glucose: Optional[float] = None
    blood_pressure: Optional[float] = None
    skin_thickness: Optional[float] = None
    insulin: Optional[float] = None
    bmi: Optional[float] = None
    diabetes_pedigree_function: Optional[float] = None
    age: Optional[float] = None

# -----------------------------
# Default (median) values from the dataset
# -----------------------------
DEFAULT_VALUES = {
    'pregnancies': 3.0,
    'glucose': 117.0,
    'blood_pressure': 72.0,
    'skin_thickness': 23.0,
    'insulin': 30.0,
    'bmi': 32.0,
    'diabetes_pedigree_function': 0.3725,
    'age': 29.0,
}

# -----------------------------
# Field mapping for OCR (Arabic + English)
# -----------------------------
FIELD_MAPPING = {
    "pregnancies": [
        "pregnancies", "pregnancy", "pregnant", "number of pregnancies",
        "حمل", "عدد مرات الحمل", "مرات الحمل",
    ],
    "glucose": [
        "glucose", "blood glucose", "glucose level", "sugar", "blood sugar",
        "جلوكوز", "سكر الدم", "الجلوكوز", "نسبة السكر",
    ],
    "blood_pressure": [
        "blood pressure", "bp", "bloodpressure", "diastolic", "systolic",
        "ضغط الدم", "الضغط",
    ],
    "skin_thickness": [
        "skin thickness", "triceps skinfold", "skinfold thickness",
        "سمك الجلد", "سمك الثنية",
    ],
    "insulin": [
        "insulin", "insulin level", "血清胰岛素",
        "أنسولين", "الأنسولين",
    ],
    "bmi": [
        "bmi", "body mass index", "body mass",
        "مؤشر كتلة الجسم", "كتلة الجسم",
    ],
    "diabetes_pedigree_function": [
        "diabetes pedigree function", "pedigree", "dpf",
        "وظيفة نسبة السكري", "النسبة الوراثية",
    ],
    "age": [
        "age", "age (years)", "patient age", "years",
        "عمر", "السن", "العمر",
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
    <title>Diabetes Predictor - التنبؤ بمرض السكري</title>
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
            max-width: 1200px;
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
            border-right: 4px solid #48bb78;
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
            direction: ltr;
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
        .result-diabetes {
            background: linear-gradient(135deg, #fee 0%, #fdd 100%);
            color: #c0392b;
            border: 2px solid #e74c3c;
        }
        .result-no-diabetes {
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
    <h1>🩺 Diabetes Prediction System</h1>
    <h1 style="font-size:24px">نظام التنبؤ بمرض السكري</h1>

    <div class="card">
        <h2>📷 Option 1: Upload Medical Report (OCR)</h2>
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

    <div class="card">
        <h2>📝 Option 2: Manual Data Entry</h2>
        <form id="patient-form">
            <div class="form-grid">
                <div class="form-group">
                    <label>Pregnancies (عدد مرات الحمل)</label>
                    <input type="number" step="1" name="pregnancies" value="3" placeholder="e.g., 3">
                </div>
                <div class="form-group">
                    <label>Glucose (نسبة الجلوكوز - mg/dL)</label>
                    <input type="number" step="1" name="glucose" value="117" placeholder="e.g., 117">
                </div>
                <div class="form-group">
                    <label>Blood Pressure (ضغط الدم - mm Hg)</label>
                    <input type="number" step="1" name="blood_pressure" value="72" placeholder="e.g., 72">
                </div>
                <div class="form-group">
                    <label>Skin Thickness (سمك الجلد - mm)</label>
                    <input type="number" step="1" name="skin_thickness" value="23" placeholder="e.g., 23">
                </div>
                <div class="form-group">
                    <label>Insulin (الأنسولين - µU/mL)</label>
                    <input type="number" step="1" name="insulin" value="30" placeholder="e.g., 30">
                </div>
                <div class="form-group">
                    <label>BMI (مؤشر كتلة الجسم)</label>
                    <input type="number" step="0.1" name="bmi" value="32.0" placeholder="e.g., 32.0">
                </div>
                <div class="form-group">
                    <label>Diabetes Pedigree Function (النسبة الوراثية)</label>
                    <input type="number" step="0.001" name="diabetes_pedigree_function" value="0.3725" placeholder="e.g., 0.3725">
                </div>
                <div class="form-group">
                    <label>Age (العمر - years)</label>
                    <input type="number" step="1" name="age" value="29" placeholder="e.g., 29">
                </div>
                <button type="submit" class="submit-btn">🔬 Predict Diabetes</button>
            </div>
        </form>
        <div class="result-box" id="result-box"></div>
        <div class="info-text">💡 The model uses 8 medical features. Results should be confirmed by medical professionals.</div>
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
        "pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "diabetes_pedigree_function", "age"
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
            resultBox.className = 'result-box result-diabetes';
            resultBox.innerHTML = '<h3>🔴 High Risk of Diabetes</h3><p>' + json.meaning + '</p><p style="font-size:14px;margin-top:10px;">⚠️ Please consult a doctor for further evaluation</p>';
        } else {
            resultBox.className = 'result-box result-no-diabetes';
            resultBox.innerHTML = '<h3>🟢 Low Risk of Diabetes</h3><p>' + json.meaning + '</p><p style="font-size:14px;margin-top:10px;">✓ Maintain a healthy lifestyle</p>';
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
        prob_debug = {"class_0": float(proba[0]), "class_1": float(proba[1])}
    except:
        prob_debug = None

    if pred == 0:
        meaning = "The person does NOT have diabetes (Non-diabetic)"
    else:
        meaning = "The person HAS diabetes (Diabetic)"

    return {
        "prediction": pred,
        "meaning": meaning,
        "probability": prob_debug,
    }