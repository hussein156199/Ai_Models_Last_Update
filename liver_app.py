from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import cv2
import numpy as np
import pytesseract
from difflib import SequenceMatcher
from typing import Optional
from fastapi.staticfiles import StaticFiles

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Explainable AI - ILPD Liver Disease")

# -----------------------------
# Load model and create explainer
# -----------------------------
model = joblib.load("models/ilpd_model.pkl")
booster = model.named_steps["clf"]
explainer = shap.TreeExplainer(booster)

# -----------------------------
# Create directory for plots
# -----------------------------
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


# -----------------------------
# Input schema
# -----------------------------
class PatientData(BaseModel):
    Age: Optional[float] = None
    Gender: Optional[int] = None
    Total_Bilirubin: Optional[float] = None
    Direct_Bilirubin: Optional[float] = None
    Alkaline_Phosphotase: Optional[float] = None
    Alamine_Aminotransferase: Optional[float] = None
    Aspartate_Aminotransferase: Optional[float] = None
    Total_Proteins: Optional[float] = None
    Albumin: Optional[float] = None
    Albumin_and_Globulin_Ratio: Optional[float] = None


# -----------------------------
# Default values
# -----------------------------
FIELD_DEFAULTS = {
    "Age": 45.0,
    "Gender": 1,
    "Total_Bilirubin": 1.0,
    "Direct_Bilirubin": 0.3,
    "Alkaline_Phosphotase": 208.0,
    "Alamine_Aminotransferase": 35.0,
    "Aspartate_Aminotransferase": 42.0,
    "Total_Proteins": 6.8,
    "Albumin": 3.1,
    "Albumin_and_Globulin_Ratio": 0.9,
}

# Arabic names for display
ARABIC_NAMES = {
    "Age": "العمر",
    "Gender": "الجنس",
    "Total_Bilirubin": "البيليروبين الكلي",
    "Direct_Bilirubin": "البيليروبين المباشر",
    "Alkaline_Phosphotase": "الفوسفاتاز القلوي",
    "Alamine_Aminotransferase": "ALT (إنزيم الكبد)",
    "Aspartate_Aminotransferase": "AST (إنزيم الكبد)",
    "Total_Proteins": "البروتين الكلي",
    "Albumin": "الألبومين",
    "Albumin_and_Globulin_Ratio": "نسبة الألبومين للجلوبيولين",
}

# -----------------------------
# COMPREHENSIVE FIELD MAPPING - All possible variations
# -----------------------------

# Age mapping
AGE_ALIASES = [
    # English variations
    "age", "age (years)", "age(years)", "age_years", "age years",
    "patient age", "pt age", "patient's age", "age of patient",
    "age (yrs)", "age yrs", "age(y)", "age y",
    "years old", "year old", "yrs old", "yr old",
    "age in years", "age (year)", "age(year)",
    # Common OCR errors
    "aqe", "aage", "agee", "agge", "ave", "a ge",
    "oge", "aye", "ase", "ags", "a9e", "a8e",
    # Arabic variations
    "عمر", "السن", "العمر", "سن", "عمر المريض",
    "السن بالسنوات", "عمر بالسنوات", "العمـر",
    # Mixed
    "age (age)", "عمر (age)", "age - years",
]

# Gender mapping
GENDER_ALIASES = [
    # English
    "gender", "sex", "gender (1=male,0=female)", "gender(1=male,0=female)",
    "m/f", "male/female", "male female", "patient gender",
    "sex (1=male,0=female)", "gender male/female", "biological sex",
    # Arabic
    "جنس", "النوع", "نوع", "جنس المريض", "نوع المريض",
    "الجنس", "النوع الاجتماعي", "الذكر/الانثى",
    # Common OCR errors
    "gendr", "gencer", "gander", "jens", "gnder", "gen der",
]

# Total Bilirubin mapping
TOTAL_BILIRUBIN_ALIASES = [
    # Full names
    "total bilirubin", "total_bilirubin", "bilirubin total",
    "bilirubin,total", "bilirubin - total", "total bilirubin (mg/dl)",
    "total bilirubin (mg/dL)", "total bilirubin mg/dl",
    "total bilirubin level", "serum total bilirubin",
    "t. bilirubin", "t bilirubin", "total bili", "total bilirub",
    "total bilir", "tbili total", "bilirubin total serum",
    # Abbreviations
    "tb", "t.b", "t.b.", "t-b", "tbili", "t bil", "tbil",
    "tb (total)", "total bil", "tot bilirubin", "tot bili",
    # Common OCR errors
    "t0tal bilirubin", "total bilirubbin", "total bilirubn",
    "totl bilirubin", "total bilribun", "tbili total",
    # Arabic
    "بيليروبين كلي", "البيليروبين الكلي", "بيليروبين كلى",
    "البيليروبين الكلى", "بيليروبين", "بيلوروبين كلي",
    # Mixed
    "total bilirubin (tb)", "tb (total bilirubin)",
]

# Direct Bilirubin mapping
DIRECT_BILIRUBIN_ALIASES = [
    # Full names
    "direct bilirubin", "direct_bilirubin", "bilirubin direct",
    "bilirubin,direct", "bilirubin - direct", "direct bilirubin (mg/dl)",
    "direct bilirubin mg/dl", "direct bilirubin level",
    "serum direct bilirubin", "d. bilirubin", "d bilirubin",
    "direct bili", "direct bilir", "direct bilirub",
    "conjugated bilirubin", "conj bilirubin", "conj. bilirubin",
    # Abbreviations
    "db", "d.b", "d.b.", "d-b", "dbil", "dbili", "d bili",
    "d bil", "db (direct)", "direct bil", "dir bilirubin",
    # Common OCR errors
    "direkt bilirubin", "direc bilirubin", "direct bilirubn",
    "dirct bilirubin", "drect bilirubin", "dbil direct",
    # Arabic
    "بيليروبين مباشر", "البيليروبين المباشر", "بيليروبين مباشر",
    "البيليروبين المباشر", "بيليروبين",
    # Mixed
    "direct bilirubin (db)", "db (direct bilirubin)",
]

# Alkaline Phosphatase mapping
ALKALINE_PHOSPHOTASE_ALIASES = [
    # Full names
    "alkaline phosphotase", "alkaline phosphatase",
    "alkaline_phosphotase", "alkaline_phosphatase",
    "phosphatase alkaline", "phosphatase,alkaline",
    "alkaline phosphatase (u/l)", "alkaline phosphotase (u/l)",
    "alkaline phosphatase u/l", "alkaline phosphatase level",
    "serum alkaline phosphatase", "alkaline phosph",
    # Abbreviations
    "alp", "a.l.p", "a.l.p.", "alkp", "alk", "ap",
    "alk phos", "alk. phos", "alk.phos", "alkphos",
    "alk phosphatase", "alk. phosphatase", "alkaline phos",
    "alkal phos", "alkal. phos", "alp (u/l)", "s.alp",
    # Common OCR errors
    "alkaline phospatase", "alkaline phosphotose",
    "alkaline phosph", "alkalin phosphatase", "alk phosp",
    # Arabic
    "فوسفاتاز قلوي", "الفوسفاتاز القلوي", "إنزيم الفوسفاتاز",
    "القلوي فوسفاتاز", "فوسفاتاز القلوية",
    # Mixed
    "alp (alkaline phosphatase)", "alkaline phosphatase (alp)",
]

# ALT (Alanine Aminotransferase) mapping
ALT_ALIASES = [
    # Full names
    "alanine aminotransferase", "alamine aminotransferase",
    "alanine_aminotransferase", "alamine_aminotransferase",
    "alanine transaminase", "alamine transaminase",
    "ala aminotransferase", "alanine aminotransf",
    "alanine aminotransferase (u/l)", "alt (u/l)",
    "alanine aminotransferase alt", "serum alanine aminotransferase",
    "alanine amino transferase", "alanine aminotransferase level",
    # Abbreviations
    "alt", "a.l.t", "a.l.t.", "alt (sgpt)", "sgpt (alt)",
    "alt/sgpt", "serum alt", "s.alt", "s alt",
    "alt level", "alt value", "alt u/l",
    # SGPT (old name)
    "sgpt", "s.g.p.t", "s.g.p.t.", "serum sgpt", "sgpt level",
    "sgpt (alt)", "sgpt u/l", "sgpt alt",
    # GPT
    "gpt", "glutamic pyruvic transaminase", "glutamic pyruvate transaminase",
    # Common OCR errors
    "alat", "alant", "alamine", "alnine", "alte", "altt",
    # Arabic
    "ألانين أمينوترانسفيراز", "إنزيم alt", "إنزيم الكبد alt",
    "الترانس امينيز", "الانين ترانس امينيز", "ناقلة امين الالانين",
    "آلت", "ألت", "الترانساميناز",
    # Mixed
    "alt (alanine aminotransferase)", "sgpt/alt",
]

# AST (Aspartate Aminotransferase) mapping
AST_ALIASES = [
    # Full names
    "aspartate aminotransferase", "aspartate_aminotransferase",
    "aspartate transaminase", "aspartic aminotransferase",
    "asp aminotransferase", "aspartate aminotransf",
    "aspartate aminotransferase (u/l)", "ast (u/l)",
    "aspartate aminotransferase ast", "serum aspartate aminotransferase",
    "aspartate amino transferase", "aspartate aminotransferase level",
    # Abbreviations
    "ast", "a.s.t", "a.s.t.", "ast (sgot)", "sgot (ast)",
    "ast/sgot", "serum ast", "s.ast", "s ast",
    "ast level", "ast value", "ast u/l",
    # SGOT (old name)
    "sgot", "s.g.o.t", "s.g.o.t.", "serum sgot", "sgot level",
    "sgot (ast)", "sgot u/l", "sgot ast",
    # GOT
    "got", "glutamic oxaloacetic transaminase", "oxaloacetic transaminase",
    # Common OCR errors
    "asat", "aspat", "aspart", "asprt", "aste", "astt",
    # Arabic
    "أسبارتات أمينوترانسفيراز", "إنزيم ast", "إنزيم الكبد ast",
    "الترانس امينيز", "اسبريتات ترانس امينيز",
    "آست", "أست", "الترانساميناز",
    # Mixed
    "ast (aspartate aminotransferase)", "sgot/ast",
]

# Total Proteins mapping
TOTAL_PROTEINS_ALIASES = [
    # Full names
    "total proteins", "total_proteins", "total protein",
    "proteins total", "protein total", "total protein (g/dl)",
    "total proteins (g/dl)", "total protein g/dl",
    "serum total protein", "total serum protein",
    "protein total serum", "total protein level",
    # Abbreviations
    "tp", "t.p", "t.p.", "t protein", "t. protein",
    "t proteins", "t. proteins", "tot protein", "tot. protein",
    "tot proteins", "total prot", "tot prot", "prot total",
    "s.total protein", "s.tp", "serum tp","TP"
    # Common OCR errors
    "total protien", "total proteine", "totl protein",
    "total protin", "total proteen", "tp total",
    # Arabic
    "بروتين كلي", "البروتين الكلي", "بروتين", "البروتين",
    "مجموع البروتين", "البروتين الكلى",
    # Mixed
    "total protein (tp)", "tp (total protein)",
]

# Albumin mapping
ALBUMIN_ALIASES = [
    # Full names
    "albumin", "albumin (g/dl)", "albumin g/dl", "serum albumin",
    "s. albumin", "s albumin", "s.albumin", "serum alb",
    "albumin level", "albumin value", "albumin serum",
    # Abbreviations
    "alb", "a.l.b", "a.l.b.", "alb.", "album", "albu",
    "s.alb", "s alb", "serum alb", "alb level",
    # Common OCR errors
    "albumine", "albu min", "alumin", "albmin", "alibumin",
    # Arabic
    "ألبومين", "الألبومين", "الزلال", "الالبومين",
    "البروتين الالبوميني", "الزلال في الدم",
    # Mixed
    "albumin (alb)", "alb (albumin)",
]

# A/G Ratio mapping
AG_RATIO_ALIASES = [
    # Full names
    "albumin globulin ratio", "albumin and globulin ratio",
    "albumin_and_globulin_ratio", "albumin/globulin ratio",
    "albumin/globulin", "albumin to globulin ratio",
    "albumin globulin ratio (a/g)", "a/g ratio value",
    "serum a/g ratio", "globulin/albumin ratio",
    # Abbreviations
    "a/g ratio", "a/g", "ag ratio", "ag_ratio", "a:g ratio",
    "a:g", "a-g ratio", "a-g", "agr", "agr ratio",
    # Common OCR errors
    "a/g", "a g ratio", "a g", "alb/glob", "alb glob ratio",
    # Arabic
    "نسبة الألبومين للجلوبيولين", "نسبة أ/ج", "نسبة البومين/جلوبيولين",
    "نسبة الالبومين", "نسبة الزلال", "نسبة الألبومين إلى الجلوبيولين",
    "نسبة أ/جلوبيولين", "نسبة A/G",
    # Mixed
    "a/g (albumin/globulin)", "albumin/globulin (a/g)",
]

# Combine all mappings
FIELD_MAPPING = {
    "Age": AGE_ALIASES,
    "Gender": GENDER_ALIASES,
    "Total_Bilirubin": TOTAL_BILIRUBIN_ALIASES,
    "Direct_Bilirubin": DIRECT_BILIRUBIN_ALIASES,
    "Alkaline_Phosphotase": ALKALINE_PHOSPHOTASE_ALIASES,
    "Alamine_Aminotransferase": ALT_ALIASES,
    "Aspartate_Aminotransferase": AST_ALIASES,
    "Total_Proteins": TOTAL_PROTEINS_ALIASES,
    "Albumin": ALBUMIN_ALIASES,
    "Albumin_and_Globulin_Ratio": AG_RATIO_ALIASES,
}

# -----------------------------
# Gender value mapping
# -----------------------------
GENDER_VALUE_MAP = {
    # Male variations
    "male": 1, "m": 1, "man": 1, "boy": 1, "gentleman": 1,
    "male patient": 1, "male (m)": 1, "m (male)": 1,
    "ذكر": 1, "رجل": 1, "ولد": 1, "ذكر بالغ": 1,
    "male (1)": 1, "1 (male)": 1, "m 1": 1,
    # Female variations
    "female": 0, "f": 0, "woman": 0, "girl": 0, "lady": 0,
    "female patient": 0, "female (f)": 0, "f (female)": 0,
    "أنثى": 0, "انثى": 0, "امرأة": 0, "بنت": 0, "أنثى بالغة": 0,
    "female (0)": 0, "0 (female)": 0, "f 0": 0,
}

# Build lookup dictionary
_ALIAS_LOOKUP = {}
for canonical, aliases in FIELD_MAPPING.items():
    for alias in aliases:
        _ALIAS_LOOKUP[alias.lower().strip()] = canonical
    _ALIAS_LOOKUP[canonical.lower().strip()] = canonical


def normalize_key(text: str) -> str:
    """Normalize OCR text for matching - handles Arabic and English."""
    text = text.lower().strip()
    # Remove units in parentheses
    text = re.sub(r'\([^)]*\)', '', text)
    # Remove common units
    text = re.sub(r'(mg/dl|mg/dL|u/l|g/dl|mmol/l|mmol/L|g/L|mg/L)', '', text)
    # Replace separators with spaces
    text = re.sub(r'[:\-_/\\•|<>]+', ' ', text)
    # Remove dots
    text = re.sub(r'\.+', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove Arabic diacritics if any
    text = re.sub(r'[ًٌٍَُِّْ]', '', text)
    return text.strip()


def similar(a, b):
    """Fuzzy matching for OCR errors."""
    return SequenceMatcher(None, a, b).ratio()


def map_field(raw_key: str) -> Optional[str]:
    """
    Map any field variant to canonical name using multiple strategies.
    """
    raw_norm = normalize_key(raw_key)

    # Strategy 1: Exact match in lookup
    if raw_norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[raw_norm]

    # Strategy 2: Compare normalized aliases
    for alias, canonical in _ALIAS_LOOKUP.items():
        if normalize_key(alias) == raw_norm:
            return canonical

    # Strategy 3: Substring match (for longer texts)
    for alias, canonical in _ALIAS_LOOKUP.items():
        norm_alias = normalize_key(alias)
        if len(norm_alias) >= 3:
            if norm_alias in raw_norm or raw_norm in norm_alias:
                return canonical

    # Strategy 4: Fuzzy matching for OCR errors (ratio > 0.75)
    for alias, canonical in _ALIAS_LOOKUP.items():
        norm_alias = normalize_key(alias)
        if len(norm_alias) >= 3:
            if similar(norm_alias, raw_norm) > 0.75:
                return canonical

    return None


def parse_gender(raw_val: str) -> Optional[int]:
    """Convert any gender representation to 0/1."""
    cleaned = raw_val.strip().lower()
    cleaned = re.sub(r'[^\w\s]', '', cleaned)

    # Direct lookup
    if cleaned in GENDER_VALUE_MAP:
        return GENDER_VALUE_MAP[cleaned]

    # Partial match
    for key, val in GENDER_VALUE_MAP.items():
        if key in cleaned:
            return val

    # Try numeric
    try:
        v = int(float(cleaned))
        if v in (0, 1):
            return v
    except ValueError:
        pass

    return None


def parse_value(canonical: str, raw_val: str) -> Optional[float]:
    """Parse value from OCR text with enhanced handling."""
    raw_val = raw_val.strip()

    # Handle Gender specially
    if canonical == "Gender":
        gender_int = parse_gender(raw_val)
        if gender_int is not None:
            return float(gender_int)
        return None

    # Remove commas and spaces from numbers
    cleaned = re.sub(r'[,\s]', '', raw_val)
    # Keep only digits, dots, and minus sign
    cleaned = re.sub(r'[^\d.\-]', '', cleaned)

    # Handle cases like ".5" -> "0.5"
    if cleaned.startswith('.'):
        cleaned = '0' + cleaned

    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_values_from_ocr(text: str) -> dict:
    """Extract key-value pairs from OCR text."""
    extracted = {}
    lines = text.split('\n')

    # Patterns for matching
    patterns = [
        # Key : Value
        r'^(.+?)\s*:\s*(.+?)\s*$',
        # Key = Value
        r'^(.+?)\s*=\s*(.+?)\s*$',
        # Key Value (space separated, value is number)
        r'^(.+?)\s+([0-9]+(?:\.[0-9]+)?)\s*$',
        # Key Value with unit
        r'^(.+?)\s+([0-9]+(?:\.[0-9]+)?)\s*(?:mg/dl|mg/dL|u/l|g/dl|mmol/l)\s*$',
    ]

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Skip date lines
        if re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', line):
            continue
        if "date" in line.lower() or "تاريخ" in line.lower():
            continue

        for pattern in patterns:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                raw_key = match.group(1).strip()
                raw_val = match.group(2).strip()
                canonical = map_field(raw_key)
                if canonical:
                    val = parse_value(canonical, raw_val)
                    if val is not None and canonical not in extracted:
                        extracted[canonical] = val
                break

    return extracted


def fill_missing_with_defaults(extracted: dict):
    """Fill missing fields with default values."""
    complete = {}
    found = []
    defaulted = []

    for field in FIELD_DEFAULTS:
        if field in extracted and extracted[field] is not None:
            complete[field] = extracted[field]
            found.append(field)
        else:
            complete[field] = FIELD_DEFAULTS[field]
            defaulted.append(field)

    return complete, found, defaulted


def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
    """Preprocess image for better OCR accuracy."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize if too small
    hh, ww = gray.shape
    if ww < 1000:
        scale = 1000 / ww
        gray = cv2.resize(gray, (int(ww * scale), int(hh * scale)), interpolation=cv2.INTER_CUBIC)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive thresholding
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)

    return thresh


# -----------------------------
# SHAP to Percentage Conversion Functions
# -----------------------------
def convert_shap_to_percentage(shap_values: dict, base_probability: float = 0.5) -> dict:
    """Convert SHAP values to percentage impact."""
    total_positive = sum(v for v in shap_values.values() if v > 0)
    total_negative = abs(sum(v for v in shap_values.values() if v < 0))
    total_impact = total_positive + total_negative

    percentage_impacts = {}

    for feature, shap_val in shap_values.items():
        if total_impact > 0:
            percentage = (abs(shap_val) / total_impact) * 100
            if shap_val < 0:
                percentage = -percentage
        else:
            percentage = 0

        percentage_impacts[feature] = {
            "shap_value": shap_val,
            "percentage": percentage,
            "absolute_percentage": abs(percentage),
            "direction": "increases" if shap_val > 0 else "decreases"
        }

    return percentage_impacts


def get_risk_factors_analysis(shap_percentages: dict, threshold: float = 10) -> dict:
    """Analyze risk factors based on SHAP percentage impacts."""
    high_risk = []
    medium_risk = []
    low_risk = []

    for feature, data in shap_percentages.items():
        abs_pct = data["absolute_percentage"]
        direction = data["direction"]
        arabic_name = ARABIC_NAMES.get(feature, feature)

        factor_info = {
            "feature": feature,
            "name": arabic_name,
            "impact_percentage": abs_pct,
            "direction": direction,
            "shap_value": data["shap_value"]
        }

        if abs_pct >= threshold:
            high_risk.append(factor_info)
        elif abs_pct >= threshold / 2:
            medium_risk.append(factor_info)
        else:
            low_risk.append(factor_info)

    return {
        "high_risk_factors": high_risk,
        "medium_risk_factors": medium_risk,
        "low_risk_factors": low_risk
    }


# -----------------------------
# HTML UI (same as before -保持原样)
# -----------------------------
@app.get("/", response_class=HTMLResponse)
def ui():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ILPD - تشخيص أمراض الكبد باستخدام الذكاء الاصطناعي</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Cairo', 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; }
        .header h1 { color: white; font-size: 2.5rem; margin-bottom: 10px; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); }
        .header p { color: rgba(255,255,255,0.9); font-size: 1.1rem; }
        .card { background: white; border-radius: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.1); margin-bottom: 30px; overflow: hidden; transition: transform 0.3s; }
        .card:hover { transform: translateY(-5px); }
        .card-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px 25px; font-size: 1.3rem; font-weight: 600; }
        .card-body { padding: 25px; }
        .upload-area { border: 3px dashed #764ba2; border-radius: 15px; padding: 40px; text-align: center; cursor: pointer; background: #f8f9ff; transition: all 0.3s; }
        .upload-area:hover { background: #f0f2ff; border-color: #667eea; }
        .upload-area input[type=file] { display: none; }
        .upload-area label { cursor: pointer; font-size: 1.1rem; color: #764ba2; font-weight: 600; }
        .upload-icon { font-size: 3rem; margin-bottom: 10px; }
        #ocr-preview { margin-top: 20px; max-width: 100%; border-radius: 10px; display: none; }
        .btn { border: none; border-radius: 10px; cursor: pointer; font-family: 'Cairo', sans-serif; font-weight: 600; transition: all 0.3s; }
        .btn-primary { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 12px 24px; font-size: 1rem; width: 100%; margin-top: 15px; }
        .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(102,126,234,0.4); }
        .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
        .btn-success { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); color: white; padding: 10px 20px; width: 100%; margin-top: 15px; }
        .btn-success:hover { transform: translateY(-2px); }
        .form-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 20px; }
        .form-group { display: flex; flex-direction: column; gap: 8px; }
        .form-group label { font-weight: 600; color: #2d3748; font-size: 0.9rem; }
        .form-group label small { color: #718096; font-weight: normal; font-size: 0.8rem; }
        .form-group input, .form-group select { padding: 10px 15px; border: 2px solid #e2e8f0; border-radius: 10px; font-size: 0.95rem; font-family: 'Cairo', sans-serif; transition: all 0.3s; }
        .form-group input:focus, .form-group select:focus { border-color: #667eea; outline: none; box-shadow: 0 0 0 3px rgba(102,126,234,0.1); }
        .result-card { background: white; border-radius: 20px; padding: 25px; margin-bottom: 30px; box-shadow: 0 20px 40px rgba(0,0,0,0.1); }
        .result-header { text-align: center; margin-bottom: 20px; }
        .result-header h3 { font-size: 1.5rem; color: #2d3748; }
        .probability-bar { background: #e2e8f0; border-radius: 20px; height: 40px; overflow: hidden; margin: 20px 0; }
        .probability-fill { background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%); height: 100%; border-radius: 20px; display: flex; align-items: center; justify-content: flex-end; padding-right: 15px; color: white; font-weight: bold; transition: width 0.5s ease; }
        .prediction-badge { display: inline-block; padding: 10px 20px; border-radius: 50px; font-size: 1.2rem; font-weight: bold; margin: 10px 0; }
        .prediction-positive { background: #fed7d7; color: #c53030; }
        .prediction-negative { background: #c6f6d5; color: #276749; }
        .shap-container { background: #f7fafc; border-radius: 15px; padding: 20px; margin-top: 20px; }
        .shap-title { font-size: 1.2rem; font-weight: bold; color: #2d3748; margin-bottom: 15px; }
        .feature-list { display: flex; flex-direction: column; gap: 10px; margin-top: 15px; }
        .feature-item { background: white; border-radius: 10px; padding: 12px; border-right: 4px solid #667eea; transition: all 0.3s; }
        .feature-item:hover { transform: translateX(-5px); box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .feature-name { font-weight: bold; color: #2d3748; display: flex; justify-content: space-between; margin-bottom: 8px; }
        .feature-impact { font-size: 0.85rem; color: #718096; }
        .impact-bar { background: #e2e8f0; border-radius: 10px; height: 8px; margin-top: 5px; overflow: hidden; }
        .impact-fill { height: 100%; border-radius: 10px; transition: width 0.3s; }
        .impact-positive { background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%); }
        .impact-negative { background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%); }
        .shap-plots { display: grid; grid-template-columns: 1fr; gap: 20px; margin-top: 20px; }
        .shap-plot { background: white; border-radius: 10px; padding: 15px; text-align: center; }
        .shap-plot img, .shap-plot iframe { max-width: 100%; border-radius: 10px; }
        .shap-plot iframe { height: 400px; width: 100%; border: none; }
        .spinner { display: none; text-align: center; padding: 20px; font-size: 1.2rem; color: #764ba2; }
        .ocr-table { width: 100%; border-collapse: collapse; margin-top: 15px; }
        .ocr-table th, .ocr-table td { padding: 10px; border: 1px solid #e2e8f0; text-align: right; }
        .ocr-table th { background: #e2e8f0; color: #2d3748; }
        .found-field { color: #38a169; font-weight: bold; }
        .missing-field { color: #e53e3e; font-style: italic; }
        .risk-summary { background: white; border-radius: 10px; padding: 15px; margin-bottom: 20px; }
        .risk-high { color: #e53e3e; }
        .risk-medium { color: #ed8936; }
        .risk-low { color: #38a169; }
        @media (max-width: 768px) { .form-grid { grid-template-columns: 1fr; } .header h1 { font-size: 1.8rem; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🩺 تشخيص أمراض الكبد باستخدام الذكاء الاصطناعي</h1>
            <p>نظام ذكي لتشخيص أمراض الكبد مع تفسير النتائج باستخدام تقنية SHAP</p>
        </div>

        <div class="card">
            <div class="card-header">📷 رفع صورة التحليل (OCR)</div>
            <div class="card-body">
                <div class="upload-area" onclick="document.getElementById('ocr-file-input').click()">
                    <div class="upload-icon">📁</div>
                    <label>اضغط هنا لاختيار صورة نتيجة التحليل</label>
                    <input type="file" id="ocr-file-input" accept="image/*">
                </div>
                <img id="ocr-preview" alt="معاينة الصورة">
                <button class="btn btn-primary" id="ocr-btn" disabled>🔍 استخراج القيم من الصورة</button>
                <div class="spinner" id="ocr-spinner">⏳ جاري معالجة الصورة...</div>
                <div id="ocr-result" style="display:none;">
                    <table class="ocr-table">
                        <thead><tr><th>الفحص</th><th>القيمة</th><th>الحالة</th></tr></thead>
                        <tbody id="ocr-table-body"></tbody>
                    </table>
                    <button class="btn btn-success" id="fill-form-btn">✏️ تعبئة النموذج بالقيم المستخرجة</button>
                </div>
            </div>
        </div>

        <div class="card">
            <div class="card-header">📝 إدخال البيانات يدوياً</div>
            <div class="card-body">
                <form id="patient-form">
                    <div class="form-grid">
                        <div class="form-group"><label>العمر (Age) <small>بالسنوات</small></label><input type="number" step="0.1" name="Age" value="45"></div>
                        <div class="form-group"><label>الجنس (Gender) <small>1=ذكر, 0=أنثى</small></label><select name="Gender"><option value="1">💙 ذكر (Male)</option><option value="0">💖 أنثى (Female)</option></select></div>
                        <div class="form-group"><label>البيليروبين الكلي (Total Bilirubin)</label><input type="number" step="0.01" name="Total_Bilirubin" value="1.3"></div>
                        <div class="form-group"><label>البيليروبين المباشر (Direct Bilirubin)</label><input type="number" step="0.01" name="Direct_Bilirubin" value="0.4"></div>
                        <div class="form-group"><label>الفوسفاتاز القلوي (Alkaline Phosphotase)</label><input type="number" name="Alkaline_Phosphotase" value="200"></div>
                        <div class="form-group"><label>ALT - إنزيم الكبد</label><input type="number" name="Alamine_Aminotransferase" value="30"></div>
                        <div class="form-group"><label>AST - إنزيم الكبد</label><input type="number" name="Aspartate_Aminotransferase" value="40"></div>
                        <div class="form-group"><label>البروتين الكلي (Total Proteins)</label><input type="number" step="0.01" name="Total_Proteins" value="6.8"></div>
                        <div class="form-group"><label>الألبومين (Albumin)</label><input type="number" step="0.01" name="Albumin" value="3.0"></div>
                        <div class="form-group"><label>نسبة الألبومين/جلوبيولين (A/G Ratio)</label><input type="number" step="0.01" name="Albumin_and_Globulin_Ratio" value="0.9"></div>
                    </div>
                    <button type="submit" class="btn btn-primary" style="margin-top: 20px;">🔬 تحليل وتشخيص</button>
                </form>
            </div>
        </div>

        <div id="result-section" style="display: none;">
            <div class="result-card" id="result-card">
                <div class="result-header"><h3>📊 نتيجة التحليل</h3></div>
                <div id="result-content"></div>
            </div>
            <div class="card" id="shap-card">
                <div class="card-header">🧠 تحليل SHAP - تفسير القرار</div>
                <div class="card-body"><div id="shap-content"></div></div>
            </div>
        </div>
    </div>

    <script>
        let ocrExtracted = {};
        const fileInput = document.getElementById('ocr-file-input');
        const ocrPreview = document.getElementById('ocr-preview');
        const ocrBtn = document.getElementById('ocr-btn');
        const ocrResultDiv = document.getElementById('ocr-result');
        const ocrTableBody = document.getElementById('ocr-table-body');
        const fillFormBtn = document.getElementById('fill-form-btn');
        const ocrSpinner = document.getElementById('ocr-spinner');

        const ALL_FIELDS = ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Proteins", "Albumin", "Albumin_and_Globulin_Ratio"];
        const ARABIC_NAMES = {"Age": "العمر", "Gender": "الجنس", "Total_Bilirubin": "البيليروبين الكلي", "Direct_Bilirubin": "البيليروبين المباشر", "Alkaline_Phosphotase": "الفوسفاتاز القلوي", "Alamine_Aminotransferase": "ALT", "Aspartate_Aminotransferase": "AST", "Total_Proteins": "البروتين الكلي", "Albumin": "الألبومين", "Albumin_and_Globulin_Ratio": "نسبة الألبومين/جلوبيولين"};

        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (!file) return;
            const reader = new FileReader();
            reader.onload = (ev) => { ocrPreview.src = ev.target.result; ocrPreview.style.display = 'block'; ocrBtn.disabled = false; };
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
                ocrTableBody.innerHTML = '';
                ALL_FIELDS.forEach(field => {
                    const isFound = json.fields_found.includes(field);
                    const val = isFound ? json.extracted_values[field] : json.default_values_used[field];
                    const statusClass = isFound ? 'found-field' : 'missing-field';
                    const statusText = isFound ? '✅ تم الاستخراج' : `⚠️ قيمة افتراضية (${json.default_values_used[field]})`;
                    ocrTableBody.innerHTML += `<tr><td>${ARABIC_NAMES[field]||field}</td><td>${val??'-'}</td><td class="${statusClass}">${statusText}</td></tr>`;
                });
                ocrResultDiv.style.display = 'block';
            } catch(err) { alert('حدث خطأ: ' + err.message); }
            finally { ocrBtn.disabled = false; ocrSpinner.style.display = 'none'; }
        });

        fillFormBtn.addEventListener('click', () => {
            const form = document.getElementById('patient-form');
            ALL_FIELDS.forEach(field => { if(ocrExtracted[field] !== undefined) { const input = form.querySelector(`[name="${field}"]`); if(input) input.value = ocrExtracted[field]; } });
            form.scrollIntoView({ behavior: 'smooth' });
        });

        document.getElementById('patient-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const data = {};
            formData.forEach((value, key) => { data[key] = parseFloat(value); });
            const response = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
            const json = await response.json();
            document.getElementById('result-section').style.display = 'block';
            const probability = (json.probability_liver_disease * 100).toFixed(1);
            const isPositive = json.prediction === 1;
            document.getElementById('result-content').innerHTML = `
                <div class="probability-bar"><div class="probability-fill" style="width: ${probability}%">${probability}%</div></div>
                <div style="text-align: center;"><div class="prediction-badge ${isPositive ? 'prediction-positive' : 'prediction-negative'}">${isPositive ? '⚠️ ارتفاع احتمالية الإصابة بأمراض الكبد' : '✅ انخفاض احتمالية الإصابة بأمراض الكبد'}</div>
                <p style="margin-top: 15px;">نسبة احتمالية الإصابة: <strong>${probability}%</strong></p></div>`;

            const percentages = json.shap_percentages;
            const riskAnalysis = json.risk_analysis;
            let shapHtml = `<div class="shap-container"><div class="shap-title">📊 تحليل تأثير العوامل على النتيجة</div><div class="risk-summary"><h4>🎯 ملخص المخاطر</h4>`;
            if(riskAnalysis.high_risk_factors && riskAnalysis.high_risk_factors.length > 0) {
                shapHtml += `<div style="margin-bottom:15px;"><strong class="risk-high">⚠️ عوامل عالية الخطورة (تأثير > 10%):</strong><ul style="margin-top:8px;margin-right:20px;">${riskAnalysis.high_risk_factors.map(f => `<li><strong>${f.name}</strong>: ${f.direction === 'increases' ? '📈 يزيد' : '📉 يقلل'} الخطر بنسبة <strong>${f.impact_percentage.toFixed(1)}%</strong></li>`).join('')}</ul></div>`;
            }
            if(riskAnalysis.medium_risk_factors && riskAnalysis.medium_risk_factors.length > 0) {
                shapHtml += `<div style="margin-bottom:15px;"><strong class="risk-medium">🟡 عوامل متوسطة الخطورة (تأثير 5-10%):</strong><ul style="margin-top:8px;margin-right:20px;">${riskAnalysis.medium_risk_factors.map(f => `<li><strong>${f.name}</strong>: ${f.direction === 'increases' ? '📈 يزيد' : '📉 يقلل'} الخطر بنسبة <strong>${f.impact_percentage.toFixed(1)}%</strong></li>`).join('')}</ul></div>`;
            }
            shapHtml += `</div><div class="feature-list">`;
            const sortedFeatures = Object.entries(percentages).sort((a,b) => Math.abs(b[1].percentage) - Math.abs(a[1].percentage));
            for(const [feature, data] of sortedFeatures) {
                const arabicName = ARABIC_NAMES[feature] || feature;
                const impactPercent = Math.abs(data.percentage);
                const isPositiveImpact = data.direction === 'increases';
                const impactClass = isPositiveImpact ? 'impact-positive' : 'impact-negative';
                shapHtml += `<div class="feature-item"><div class="feature-name"><span>${arabicName}</span><span style="color: ${isPositiveImpact ? '#e53e3e' : '#38a169'};">${data.percentage > 0 ? '+' : ''}${data.percentage.toFixed(1)}%</span></div>
                <div class="feature-impact">${isPositiveImpact ? 'يزيد من خطر المرض' : 'يقلل من خطر المرض'}</div>
                <div class="impact-bar"><div class="impact-fill ${impactClass}" style="width: ${Math.min(impactPercent,100)}%"></div></div>
                <div style="font-size:0.7rem; color:#a0aec0; margin-top:5px;">القيمة: ${data.shap_value > 0 ? '+' : ''}${data.shap_value.toFixed(3)}</div></div>`;
            }
            shapHtml += `</div></div><div class="shap-plots"><div class="shap-plot"><h4>📈 رسم بياني SHAP</h4><img src="${json.shap_bar_plot}" alt="SHAP Bar Plot"></div><div class="shap-plot"><h4>🎯 تفسير القرار</h4><iframe src="${json.shap_force_html_path}"></iframe></div></div>`;
            document.getElementById('shap-content').innerHTML = shapHtml;
            document.getElementById('result-section').scrollIntoView({ behavior: 'smooth' });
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

    configs = ["--psm 6", "--psm 4", "--psm 11", "--psm 3"]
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
        "default_values_used": {f: FIELD_DEFAULTS[f] for f in defaulted_fields},
    }


# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: PatientData):
    df_raw = pd.DataFrame([data.dict()])

    X_processed = model.named_steps["preprocessor"].transform(df_raw)

    pred = booster.predict(X_processed)[0]
    proba = booster.predict_proba(X_processed)[0, 1]

    shap_values = explainer.shap_values(X_processed)
    shap_vec = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
    shap_dict = dict(zip(df_raw.columns, shap_vec))

    shap_percentages = convert_shap_to_percentage(shap_dict)
    risk_analysis = get_risk_factors_analysis(shap_percentages)

    bar_path = os.path.join(PLOT_DIR, "shap_bar_plot.png")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['#e53e3e' if x > 0 else '#38a169' for x in shap_vec]
    ax1.barh(df_raw.columns, shap_vec, color=colors)
    ax1.set_xlabel("SHAP Value", fontsize=12)
    ax1.set_title("SHAP Values Impact", fontsize=14, fontweight='bold')
    ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax1.grid(axis='x', alpha=0.3)
    percentages = [shap_percentages[col]["percentage"] for col in df_raw.columns]
    colors_pct = ['#e53e3e' if p > 0 else '#38a169' for p in percentages]
    ax2.barh(df_raw.columns, percentages, color=colors_pct)
    ax2.set_xlabel("Percentage Impact (%)", fontsize=12)
    ax2.set_title("Percentage Impact on Prediction", fontsize=14, fontweight='bold')
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches='tight')
    plt.close()

    force_html_path = os.path.join(PLOT_DIR, "shap_force_plot.html")
    force_plot = shap.force_plot(explainer.expected_value, shap_vec, df_raw, matplotlib=False)
    shap.save_html(force_html_path, force_plot)

    return {
        "prediction": int(pred),
        "probability_liver_disease": float(proba),
        "explanation": shap_dict,
        "shap_percentages": shap_percentages,
        "risk_analysis": risk_analysis,
        "shap_bar_plot": "/" + bar_path,
        "shap_force_html_path": "/plots/shap_force_plot.html"
    }


# -----------------------------
# Serve plots folder
# -----------------------------
app.mount("/plots", StaticFiles(directory=PLOT_DIR), name="plots")



