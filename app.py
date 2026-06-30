"""
🌾 AI Crop Advisor - Modern Dashboard
=====================================
A comprehensive crop recommendation and yield prediction system
aligned with the crop_recommendation.ipynb training pipeline.

Features:
- Crop Classification (LightGBM, ExtraTrees, CatBoost)
- Yield Regression (LightGBM with Optuna)
- Agro-Zone Clustering (KMeans)
- SHAP Explainability
- Counterfactual Analysis
- Interactive Visualizations
- Prediction Logging

Author: AI Crop Advisor Team
Version: 2.0
"""

import os
import json
import datetime
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Plotting
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="🌾 AI Crop Advisor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo',
        'Report a bug': 'https://github.com/your-repo/issues',
        'About': '# AI Crop Advisor\nIntelligent Crop Recommendation System'
    }
)

# =============================================================================
# CUSTOM CSS - MODERN STYLING
# =============================================================================
st.markdown("""
<style>
    /* ===== GLOBAL STYLES ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    }
    
    /* ===== HEADER ===== */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0d9488 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 20px 40px rgba(15, 23, 42, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        animation: pulse 4s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 0.5; }
        50% { transform: scale(1.1); opacity: 0.3; }
    }
    
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        position: relative;
        z-index: 1;
    }
    
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        position: relative;
        z-index: 1;
    }
    
    .header-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        margin-top: 1rem;
        backdrop-filter: blur(10px);
        position: relative;
        z-index: 1;
    }
    
    /* ===== METRIC CARDS ===== */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        margin-bottom: 1rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 4px;
        height: 100%;
        background: linear-gradient(180deg, #0d9488 0%, #0891b2 100%);
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(0,0,0,0.12);
    }
    
    .metric-card h3 {
        color: #64748b;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    
    .metric-card .subtitle {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    
    /* ===== PREDICTION CARDS ===== */
    .prediction-card {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 20px 40px rgba(99, 102, 241, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .prediction-card::after {
        content: '🌾';
        position: absolute;
        font-size: 8rem;
        opacity: 0.1;
        right: -20px;
        bottom: -20px;
    }
    
    .prediction-card h2 {
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        opacity: 0.9;
        margin-bottom: 0.5rem;
    }
    
    .prediction-card .crop-name {
        font-size: 2.5rem;
        font-weight: 700;
        text-transform: capitalize;
        margin: 0.5rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .prediction-card .confidence {
        font-size: 1.1rem;
        opacity: 0.9;
        background: rgba(255,255,255,0.2);
        padding: 0.3rem 1rem;
        border-radius: 20px;
        display: inline-block;
        margin-top: 0.5rem;
    }
    
    /* ===== YIELD CARD ===== */
    .yield-card {
        background: linear-gradient(135deg, #059669 0%, #10b981 50%, #34d399 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 20px 40px rgba(5, 150, 105, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .yield-card::after {
        content: '📊';
        position: absolute;
        font-size: 6rem;
        opacity: 0.1;
        right: -10px;
        bottom: -10px;
    }
    
    .yield-card h2 {
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        opacity: 0.9;
    }
    
    .yield-card .yield-value {
        font-size: 3.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .yield-card .yield-unit {
        font-size: 1rem;
        opacity: 0.8;
    }
    
    /* ===== ZONE CARD ===== */
    .zone-card {
        background: linear-gradient(135deg, #0891b2 0%, #06b6d4 50%, #22d3ee 100%);
        padding: 1.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 15px 30px rgba(8, 145, 178, 0.3);
    }
    
    .zone-card .zone-icon {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    .zone-card .zone-name {
        font-size: 1.3rem;
        font-weight: 600;
    }
    
    /* ===== ZONE BADGES ===== */
    .zone-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1.2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    .zone-dry { 
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); 
        color: #78350f; 
    }
    .zone-semi-arid { 
        background: linear-gradient(135deg, #fb923c 0%, #f97316 100%); 
        color: #7c2d12; 
    }
    .zone-humid { 
        background: linear-gradient(135deg, #34d399 0%, #10b981 100%); 
        color: #064e3b; 
    }
    .zone-wet { 
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%); 
        color: #1e3a8a; 
    }
    .zone-unknown { 
        background: linear-gradient(135deg, #9ca3af 0%, #6b7280 100%); 
        color: #1f2937; 
    }
    
    /* ===== INFO CARDS ===== */
    .info-card {
        background: linear-gradient(135deg, #3b82f6 0%, #6366f1 100%);
        padding: 1.5rem;
        border-radius: 16px;
        color: white;
        margin: 1rem 0;
    }
    
    .success-card {
        background: linear-gradient(135deg, #10b981 0%, #34d399 100%);
        padding: 1.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
    }
    
    .warning-card {
        background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);
        padding: 1.5rem;
        border-radius: 16px;
        color: #78350f;
        text-align: center;
    }
    
    .error-card {
        background: linear-gradient(135deg, #ef4444 0%, #f87171 100%);
        padding: 1.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
    }
    
    /* ===== RECOMMENDATION ITEMS ===== */
    .recommendation-item {
        background: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin: 0.75rem 0;
        border-left: 4px solid #10b981;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        transition: all 0.2s ease;
    }
    
    .recommendation-item:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .recommendation-item.warning {
        border-left-color: #f59e0b;
    }
    
    .recommendation-item.info {
        border-left-color: #3b82f6;
    }
    
/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}

section[data-testid="stSidebar"] .stMarkdown {
    color: #e2e8f0;
}

section[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
}

section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] .stSlider label {
    color: #cbd5e1 !important;
}

/* FIX: Checkbox visibility in dark sidebar */
section[data-testid="stSidebar"] .stCheckbox {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox label {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox label span {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox label p {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox > label > div > p {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox [data-testid="stMarkdownContainer"] p {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] [data-baseweb="checkbox"] {
    border-color: #94a3b8 !important;
    background-color: rgba(255, 255, 255, 0.1) !important;
}

section[data-testid="stSidebar"] [data-baseweb="checkbox"]:hover {
    border-color: #e2e8f0 !important;
    background-color: rgba(255, 255, 255, 0.2) !important;
}

/* Checkbox text next to the box */
section[data-testid="stSidebar"] .stCheckbox [data-testid="stWidgetLabel"] {
    color: #e2e8f0 !important;
}

section[data-testid="stSidebar"] .stCheckbox [data-testid="stWidgetLabel"] p {
    color: #e2e8f0 !important;
}

/* ===== BUTTONS ===== */
    /* ===== BUTTONS ===== */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.8rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1rem;
        letter-spacing: 0.5px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* ===== TABS ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #f1f5f9;
        padding: 0.5rem;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        color: #64748b;
    }
    
    .stTabs [aria-selected="true"] {
        background: white;
        color: #6366f1;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* ===== EXPANDER ===== */
    .streamlit-expanderHeader {
        background: #f8fafc;
        border-radius: 12px;
        font-weight: 600;
        color: #334155;
    }
    
    .streamlit-expanderContent {
        background: white;
        border-radius: 0 0 12px 12px;
    }
    
    /* ===== DATAFRAME ===== */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* ===== FEATURE CARDS ===== */
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    
    .feature-card .icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .feature-card h3 {
        color: #1e293b;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .feature-card p {
        color: #64748b;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    
    /* ===== FOOTER ===== */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 3rem;
        border-top: 1px solid #e2e8f0;
    }
    
    .footer a {
        color: #6366f1;
        text-decoration: none;
    }
    
    /* ===== ANIMATIONS ===== */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .animate-fade-in {
        animation: fadeIn 0.5s ease-out;
    }
    
    /* ===== PROGRESS INDICATOR ===== */
    .progress-container {
        background: #e2e8f0;
        border-radius: 10px;
        height: 8px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    
    .progress-bar {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .progress-high { background: linear-gradient(90deg, #10b981 0%, #34d399 100%); }
    .progress-medium { background: linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%); }
    .progress-low { background: linear-gradient(90deg, #ef4444 0%, #f87171 100%); }
    
    /* ===== STAT GRID ===== */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 1rem;
    }
    
    .stat-item {
        text-align: center;
        padding: 1rem;
        background: #f8fafc;
        border-radius: 12px;
    }
    
    .stat-item .stat-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e293b;
    }
    
    .stat-item .stat-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CONSTANTS & PATHS (Aligned with training notebook)
# =============================================================================
MODEL_DIR = Path("models")
DATA_LOG_DIR = Path("data_logs")
RESULTS_DIR = Path("results")

# Create directories
DATA_LOG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Feature definitions - MUST MATCH TRAINING NOTEBOOK EXACTLY
NUMERIC_FEATURES = [
    'Nitrogen', 'Phosphorus', 'Potassium', 'Moisture',
    'Temperature', 'Humidity', 'Temp_norm', 'Temp_x_Hum',
    'Soil_Fertility_Index'
]

CATEGORICAL_FEATURES = ['SoilType_Code', 'State_Code', 'Agro_Label_Code']

CLASSIFICATION_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REGRESSION_FEATURES = [
    'Nitrogen', 'Phosphorus', 'Potassium', 'Moisture',
    'Temperature', 'Humidity', 'Temp_norm', 'Temp_x_Hum',
    'Soil_Fertility_Index', 'Moisture_x_N', 'SoilFertility_x_Phosphorus',
    'SoilType_Code', 'State_Code', 'Agro_Label_Code'
]

CLUSTER_FEATURES = ['Soil_Fertility_Index', 'Temp_norm', 'Temp_x_Hum', 'Moisture']

# Controllable features for counterfactuals
CONTROLLABLE_FEATURES = {
    "Nitrogen": {"min": 0.0, "max": 500.0, "unit": "kg/ha", "step": 5.0},
    "Phosphorus": {"min": 0.0, "max": 300.0, "unit": "kg/ha", "step": 2.0},
    "Potassium": {"min": 0.0, "max": 500.0, "unit": "kg/ha", "step": 5.0},
    "Moisture": {"min": 0.0, "max": 1.0, "unit": "ratio", "step": 0.01},
    "Soil_Fertility_Index": {"min": 0.0, "max": 500.0, "unit": "index", "step": 5.0}
}

# Zone styling
ZONE_STYLES = {
    'Dry Zone': {'icon': '🏜️', 'color': '#fbbf24', 'class': 'zone-dry'},
    'Semi-Arid Zone': {'icon': '🌵', 'color': '#fb923c', 'class': 'zone-semi-arid'},
    'Humid Zone': {'icon': '🌿', 'color': '#34d399', 'class': 'zone-humid'},
    'Wet Zone': {'icon': '🌧️', 'color': '#60a5fa', 'class': 'zone-wet'},
    'Unknown': {'icon': '❓', 'color': '#9ca3af', 'class': 'zone-unknown'}
}

# =============================================================================
# MODEL LOADING
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_pickle(path: Path) -> Optional[Any]:
    """Load a pickle file with error handling."""
    try:
        if path.exists():
            return joblib.load(path)
    except Exception as e:
        st.warning(f"⚠️ Could not load {path.name}: {e}")
    return None

def load_json_file(path: Path) -> Optional[Dict]:
    """Load a JSON file with error handling."""
    try:
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
    except Exception as e:
        st.warning(f"⚠️ Could not load {path.name}: {e}")
    return None

@st.cache_resource(show_spinner=False)
def load_all_models() -> Dict[str, Any]:
    """Load all models, encoders, and configurations."""
    
    with st.spinner("🔄 Loading models..."):
        models = {}
        
        # Classification models
        models['lgb_class'] = load_pickle(MODEL_DIR / "lightgbm_class.pkl")
        models['et_class'] = load_pickle(MODEL_DIR / "extratrees_class.pkl")
        models['cb_class'] = load_pickle(MODEL_DIR / "catboost_class.pkl")
        
        # Regression model
        models['lgb_reg'] = load_pickle(MODEL_DIR / "lightgbm_regressor_optuna.pkl")
        
        # Clustering
        models['kmeans'] = load_pickle(MODEL_DIR / "kmeans_agrozone.pkl")
        
        # Label Encoders
        models['le_crop'] = load_pickle(MODEL_DIR / "le_crop.pkl")
        models['le_soil'] = load_pickle(MODEL_DIR / "le_soil.pkl")
        models['le_state'] = load_pickle(MODEL_DIR / "le_state.pkl")
        models['le_agro'] = load_pickle(MODEL_DIR / "le_agro.pkl")
        
        # Preprocessing
        models['class_preproc'] = load_pickle(MODEL_DIR / "class_preproc.pkl")
        models['agro_map'] = load_pickle(MODEL_DIR / "agro_zone_labels.pkl")
        models['reg_features'] = load_pickle(MODEL_DIR / "reg_features.pkl")
        
        # JSON configurations
        models['norm_params'] = load_json_file(MODEL_DIR / "norm_params.json") or {
            "temp_min": 10.0, "temp_max": 50.0
        }
        models['reg_meta'] = load_json_file(MODEL_DIR / "reg_meta.json")
        models['class_meta'] = load_json_file(MODEL_DIR / "classification_metadata.json")
        
    return models

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def safe_float(x: Any, default: float = 0.0) -> float:
    """Safely convert value to float."""
    try:
        return float(x)
    except (ValueError, TypeError):
        return default

def engineer_features(
    N: float, P: float, K: float, 
    Moisture: float, Temperature: float, Humidity: float,
    norm_params: Dict
) -> Dict[str, float]:
    """
    Engineer features matching the training pipeline EXACTLY.
    Uses the same normalization parameters from training to prevent data leakage.
    """
    features = {}
    
    # Base features
    features['Nitrogen'] = safe_float(N)
    features['Phosphorus'] = safe_float(P)
    features['Potassium'] = safe_float(K)
    features['Moisture'] = safe_float(Moisture)
    features['Temperature'] = safe_float(Temperature)
    features['Humidity'] = safe_float(Humidity)
    
    # Soil Fertility Index = (N + P + K) / 3
    features['Soil_Fertility_Index'] = (
        features['Nitrogen'] + features['Phosphorus'] + features['Potassium']
    ) / 3.0
    
    # Temperature normalization using TRAINING parameters (NO DATA LEAKAGE)
    temp_min = norm_params.get('temp_min', 10.0)
    temp_max = norm_params.get('temp_max', 50.0)
    denom = max(temp_max - temp_min, 1e-6)
    features['Temp_norm'] = float(np.clip(
        (features['Temperature'] - temp_min) / denom, 0.0, 1.0
    ))
    
    # Interaction features
    features['Temp_x_Hum'] = features['Temperature'] * features['Humidity']
    features['Moisture_x_N'] = features['Moisture'] * features['Nitrogen']
    features['SoilFertility_x_Phosphorus'] = features['Soil_Fertility_Index'] * features['Phosphorus']
    
    return features

def predict_agro_zone(
    features: Dict[str, float], 
    models: Dict[str, Any]
) -> Tuple[int, str, int]:
    """
    Predict agro-zone using trained KMeans clustering.
    Returns: (cluster_code, zone_label, encoded_label_code)
    """
    kmeans = models.get('kmeans')
    agro_map = models.get('agro_map')
    le_agro = models.get('le_agro')
    
    if kmeans is None:
        return 0, "Unknown", 0
    
    try:
        # Prepare cluster features in EXACT order from training
        cluster_data = np.array([
            features.get('Soil_Fertility_Index', 0.0),
            features.get('Temp_norm', 0.0),
            features.get('Temp_x_Hum', 0.0),
            features.get('Moisture', 0.0)
        ], dtype=np.float64).reshape(1, -1)
        
        # Predict cluster
        cluster_code = int(kmeans.predict(cluster_data)[0])
        
        # Map cluster to readable label
        zone_label = f"Zone_{cluster_code}"
        if agro_map and "cluster_to_label" in agro_map:
            zone_label = agro_map["cluster_to_label"].get(cluster_code, zone_label)
        
        # Encode label for model input
        label_code = 0
        if le_agro is not None:
            try:
                label_code = int(le_agro.transform([zone_label])[0])
            except (ValueError, KeyError):
                label_code = 0
        
        return cluster_code, zone_label, label_code
    
    except Exception as e:
        st.warning(f"⚠️ Agro-zone prediction failed: {e}")
        return 0, "Unknown", 0

def prepare_classification_input(
    features: Dict[str, float],
    soil_code: int, state_code: int, agro_code: int,
    models: Dict[str, Any]
) -> pd.DataFrame:
    """
    Prepare feature DataFrame for classification model.
    Applies the same preprocessing pipeline used during training.
    """
    # Build feature dictionary
    row = features.copy()
    row['SoilType_Code'] = soil_code
    row['State_Code'] = state_code
    row['Agro_Label_Code'] = agro_code
    
    # Get preprocessing pipeline
    class_preproc = models.get('class_preproc')
    
    if class_preproc is not None:
        try:
            num_features = class_preproc.get('num_features', NUMERIC_FEATURES)
            transformer = class_preproc.get('transformer')
            all_features = class_preproc.get('all_features', CLASSIFICATION_FEATURES)
            
            # Create DataFrame with numeric features
            df_num = pd.DataFrame([{f: row.get(f, 0.0) for f in num_features}])
            
            if transformer is not None:
                # Apply scaler transform
                df_num_scaled = pd.DataFrame(
                    transformer.transform(df_num),
                    columns=num_features
                )
            else:
                df_num_scaled = df_num
            
            # Add categorical features
            df_cat = pd.DataFrame([{
                'SoilType_Code': soil_code,
                'State_Code': state_code,
                'Agro_Label_Code': agro_code
            }])
            
            # Combine and reorder to match training feature order
            df_combined = pd.concat([df_num_scaled, df_cat], axis=1)
            df_final = pd.DataFrame([{f: df_combined.iloc[0].get(f, 0.0) for f in all_features}])
            
            return df_final
            
        except Exception as e:
            st.warning(f"⚠️ Preprocessing failed, using raw features: {e}")
    
    # Fallback: raw features in standard order
    return pd.DataFrame([{f: row.get(f, 0.0) for f in CLASSIFICATION_FEATURES}])

def prepare_regression_input(
    features: Dict[str, float],
    soil_code: int, state_code: int, agro_code: int,
    models: Dict[str, Any]
) -> pd.DataFrame:
    """
    Prepare feature DataFrame for regression model.
    Uses the exact feature order saved during training.
    """
    # Build feature dictionary
    row = features.copy()
    row['SoilType_Code'] = soil_code
    row['State_Code'] = state_code
    row['Agro_Label_Code'] = agro_code
    
    # Get saved feature order from training
    reg_features_pack = models.get('reg_features')
    feature_order = REGRESSION_FEATURES
    
    if reg_features_pack and 'features' in reg_features_pack:
        feature_order = reg_features_pack['features']
    
    # Create DataFrame with exact feature order
    return pd.DataFrame([{f: row.get(f, 0.0) for f in feature_order}])

def predict_crop(
    X: pd.DataFrame, 
    models: Dict[str, Any], 
    model_name: str = 'lightgbm'
) -> Tuple[str, float, Optional[np.ndarray], Optional[str]]:
    """
    Predict crop using classification model.
    Returns: (crop_name, confidence, probabilities, error_message)
    """
    # Select model
    model_map = {
        'lightgbm': models.get('lgb_class'),
        'extratrees': models.get('et_class'),
        'catboost': models.get('cb_class')
    }
    model = model_map.get(model_name.lower(), models.get('lgb_class'))
    le_crop = models.get('le_crop')
    
    if model is None:
        return "Unknown", 0.0, None, "Classification model not loaded"
    
    try:
        # Predict probabilities
        proba = model.predict_proba(X)
        pred_idx = int(np.argmax(proba, axis=1)[0])
        confidence = float(np.max(proba))
        
        # Decode crop name
        crop_name = str(pred_idx)
        if le_crop is not None:
            try:
                crop_name = le_crop.inverse_transform([pred_idx])[0]
            except (ValueError, IndexError):
                crop_name = f"Crop_{pred_idx}"
        
        return crop_name, confidence, proba.flatten(), None
        
    except Exception as e:
        return "Unknown", 0.0, None, str(e)

def predict_yield(
    X: pd.DataFrame, 
    models: Dict[str, Any]
) -> Tuple[float, Optional[str]]:
    """
    Predict yield using regression model.
    Returns: (yield_value, error_message)
    """
    model = models.get('lgb_reg')
    reg_meta = models.get('reg_meta')
    
    if model is None:
        return 0.0, "Regression model not loaded"
    
    try:
        # Predict
        raw_pred = model.predict(X)
        yield_val = float(np.array(raw_pred).flatten()[0])
        
        # Inverse transform if log1p was used during training
        if reg_meta and reg_meta.get('target_transform') == 'log1p':
            yield_val = float(np.expm1(yield_val))
        
        return max(yield_val, 0.0), None
        
    except Exception as e:
        return 0.0, str(e)

def compute_shap_values(
    X: pd.DataFrame, 
    model: Any,
    model_type: str = 'regression'
) -> Tuple[Optional[pd.Series], Optional[Any], Optional[str]]:
    """
    Compute SHAP values with proper handling of different output formats.
    Returns: (shap_series, raw_shap_values, error_message)
    """
    if not SHAP_AVAILABLE:
        return None, None, "SHAP not installed"
    
    if model is None:
        return None, None, "Model not available"
    
    try:
        # Create explainer
        explainer = shap.TreeExplainer(model)
        
        # Compute SHAP values
        shap_values = explainer.shap_values(X)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            # Old format: list of arrays (one per class)
            # Average absolute values across classes
            stacked = np.stack([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
            mean_shap = stacked.mean(axis=0)
        elif isinstance(shap_values, np.ndarray):
            if len(shap_values.shape) == 3:
                # New format: 3D array (samples, features, classes)
                mean_shap = np.abs(shap_values).mean(axis=(0, 2))
            elif len(shap_values.shape) == 2:
                # 2D array (samples, features)
                mean_shap = shap_values[0] if len(shap_values) == 1 else shap_values.mean(axis=0)
            else:
                mean_shap = shap_values.flatten()
        else:
            return None, None, f"Unexpected SHAP output type: {type(shap_values)}"
        
        # Ensure correct length
        mean_shap = np.asarray(mean_shap).flatten()
        if len(mean_shap) != len(X.columns):
            if len(mean_shap) > len(X.columns):
                mean_shap = mean_shap[:len(X.columns)]
            else:
                mean_shap = np.pad(mean_shap, (0, len(X.columns) - len(mean_shap)))
        
        shap_series = pd.Series(mean_shap, index=X.columns)
        return shap_series, shap_values, None
        
    except Exception as e:
        return None, None, str(e)

def run_counterfactual_analysis(
    base_X: pd.DataFrame,
    models: Dict[str, Any],
    n_results: int = 10
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Generate counterfactual predictions by varying controllable features.
    Returns: (results_dataframe, error_message)
    """
    model = models.get('lgb_reg')
    
    if model is None:
        return None, "Regression model not available"
    
    base_pred, err = predict_yield(base_X, models)
    if err:
        return None, f"Base prediction failed: {err}"
    
    base_vals = base_X.iloc[0].to_dict()
    results = []
    
    # Variation percentages
    delta_pcts = [-0.30, -0.20, -0.10, 0.10, 0.20, 0.30]
    
    for feat, config in CONTROLLABLE_FEATURES.items():
        if feat not in base_X.columns:
            continue
        
        base_val = safe_float(base_vals.get(feat, 0.0))
        min_val, max_val = config['min'], config['max']
        
        for delta in delta_pcts:
            # Calculate new value
            if abs(base_val) > 1e-6:
                new_val = base_val * (1.0 + delta)
            else:
                new_val = config['step'] * np.sign(delta) * abs(delta) * 10
            
            new_val = float(np.clip(new_val, min_val, max_val))
            
            if np.isclose(new_val, base_val, rtol=0.01):
                continue
            
            # Create modified input
            modified = base_vals.copy()
            modified[feat] = new_val
            
            # Update interaction features
            if 'Moisture_x_N' in modified:
                modified['Moisture_x_N'] = modified.get('Moisture', 0) * modified.get('Nitrogen', 0)
            if 'SoilFertility_x_Phosphorus' in modified:
                modified['SoilFertility_x_Phosphorus'] = (
                    modified.get('Soil_Fertility_Index', 0) * modified.get('Phosphorus', 0)
                )
            
            # Predict with modified values
            X_mod = pd.DataFrame([modified], columns=base_X.columns)
            pred_yield, pred_err = predict_yield(X_mod, models)
            
            if pred_err:
                continue
            
            improvement = pred_yield - base_pred
            results.append({
                'Feature': feat,
                'Change': f"{delta*100:+.0f}%",
                'Original': round(base_val, 2),
                'New Value': round(new_val, 2),
                'Unit': config['unit'],
                'Predicted Yield': round(pred_yield, 3),
                'Improvement': round(improvement, 3),
                'Improvement %': round((improvement / max(base_pred, 1e-6)) * 100, 1)
            })
    
    if not results:
        return pd.DataFrame(), None
    
    df = pd.DataFrame(results)
    df = df.sort_values('Improvement', ascending=False).reset_index(drop=True)
    return df.head(n_results), None

def generate_recommendations(
    shap_values: Optional[pd.Series],
    cf_df: Optional[pd.DataFrame],
    base_features: Dict[str, float],
    predicted_yield: float,
    crop_name: str
) -> List[Dict[str, str]]:
    """
    Generate actionable recommendations based on SHAP and counterfactuals.
    Returns list of recommendation dictionaries with 'type', 'text', and 'priority'.
    """
    recommendations = []
    
    # SHAP-based recommendations
    if shap_values is not None:
        controllable = [f for f in shap_values.index if f in CONTROLLABLE_FEATURES]
        controllable_shap = shap_values[controllable]
        
        if not controllable_shap.empty:
            top_positive = controllable_shap[controllable_shap > 0].nlargest(2)
            top_negative = controllable_shap[controllable_shap < 0].nsmallest(2)
            
            for feat, impact in top_positive.items():
                config = CONTROLLABLE_FEATURES[feat]
                current = base_features.get(feat, 0)
                suggested = min(current * 1.15 if current > 1e-6 else config['step'], config['max'])
                
                if not np.isclose(suggested, current, rtol=0.05):
                    recommendations.append({
                        'type': 'positive',
                        'text': f"📈 **Increase {feat}** from {current:.1f} to {suggested:.1f} {config['unit']} — High positive impact ({impact:.3f})",
                        'priority': 'high'
                    })
            
            for feat, impact in top_negative.items():
                if abs(impact) > 0.05:
                    config = CONTROLLABLE_FEATURES[feat]
                    current = base_features.get(feat, 0)
                    recommendations.append({
                        'type': 'warning',
                        'text': f"⚠️ **Review {feat}** level ({current:.1f} {config['unit']}) — Currently has negative impact ({impact:.3f})",
                        'priority': 'medium'
                    })
    
    # Counterfactual-based recommendations
    if cf_df is not None and not cf_df.empty:
        positive = cf_df[cf_df['Improvement'] > 0.01]
        if not positive.empty:
            best = positive.iloc[0]
            recommendations.append({
                'type': 'info',
                'text': f"🎯 **Quick Win**: Adjust {best['Feature']} from {best['Original']} to {best['New Value']} {best['Unit']} — Expected gain: +{best['Improvement']:.3f} ({best['Improvement %']:+.1f}%)",
                'priority': 'high'
            })
    
    # Yield-based general recommendations
    if predicted_yield < 2.0:
        recommendations.append({
            'type': 'warning',
            'text': "🔴 **Low yield predicted** — Consider comprehensive soil testing and nutrient supplementation strategy",
            'priority': 'high'
        })
    elif predicted_yield > 5.0:
        recommendations.append({
            'type': 'positive',
            'text': "🟢 **Excellent conditions** — Current parameters are well-optimized for high yield",
            'priority': 'low'
        })
    else:
        recommendations.append({
            'type': 'info',
            'text': f"✅ **Moderate yield expected** — Fine-tuning {crop_name} growing conditions could improve results",
            'priority': 'medium'
        })
    
    # Crop-specific tip
    recommendations.append({
        'type': 'info',
        'text': f"💡 **Tip**: {crop_name.title()} typically performs best with balanced NPK ratios and optimal soil moisture",
        'priority': 'low'
    })
    
    return recommendations

def log_prediction(
    inputs: Dict[str, Any],
    predictions: Dict[str, Any],
    recommendations: List[Dict[str, str]]
) -> bool:
    """Log prediction to CSV file for tracking."""
    try:
        log_file = DATA_LOG_DIR / "prediction_log.csv"
        
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            **inputs,
            **predictions,
            "top_recommendation": recommendations[0]['text'] if recommendations else ""
        }
        
        df = pd.DataFrame([log_entry])
        
        if log_file.exists():
            df.to_csv(log_file, mode='a', header=False, index=False)
        else:
            df.to_csv(log_file, index=False)
        
        return True
        
    except Exception as e:
        st.warning(f"⚠️ Logging failed: {e}")
        return False

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def create_gauge_chart(value: float, title: str = "Confidence", max_val: float = 100) -> go.Figure:
    """Create a modern gauge chart."""
    # Determine color based on value
    if value >= 75:
        color = "#10b981"
    elif value >= 50:
        color = "#f59e0b"
    else:
        color = "#ef4444"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 16, 'color': '#334155'}},
        number={'font': {'size': 32, 'color': '#0f172a'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [0, max_val], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
            'bar': {'color': color, 'thickness': 0.75},
            'bgcolor': "#e2e8f0",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 50], 'color': '#fee2e2'},
                {'range': [50, 75], 'color': '#fef3c7'},
                {'range': [75, 100], 'color': '#d1fae5'}
            ],
            'threshold': {
                'line': {'color': "#0f172a", 'width': 2},
                'thickness': 0.8,
                'value': value
            }
        }
    ))
    
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': "Inter, sans-serif"}
    )
    
    return fig

def create_top_crops_chart(proba: np.ndarray, le_crop, top_n: int = 5) -> go.Figure:
    """Create horizontal bar chart for top crop predictions."""
    if proba is None or le_crop is None:
        return None
    
    top_indices = np.argsort(proba)[-top_n:][::-1]
    
    try:
        crop_names = [le_crop.inverse_transform([i])[0].title() for i in top_indices]
    except:
        crop_names = [f"Crop {i}" for i in top_indices]
    
    probabilities = [proba[i] * 100 for i in top_indices]
    
    # Color gradient
    colors = ['#6366f1', '#8b5cf6', '#a855f7', '#c084fc', '#d8b4fe'][:top_n]
    
    fig = go.Figure(go.Bar(
        x=probabilities,
        y=crop_names,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(width=0)
        ),
        text=[f'{p:.1f}%' for p in probabilities],
        textposition='outside',
        textfont=dict(size=12, color='#334155')
    ))
    
    fig.update_layout(
        title=dict(text="Top Predictions", font=dict(size=16, color='#0f172a')),
        xaxis=dict(
            title="Probability (%)",
            range=[0, max(probabilities) * 1.25],
            showgrid=True,
            gridcolor='#e2e8f0'
        ),
        yaxis=dict(title=""),
        height=280,
        margin=dict(l=10, r=60, t=50, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif")
    )
    
    return fig

def create_feature_radar(features: Dict[str, float]) -> go.Figure:
    """Create radar chart for input feature visualization."""
    # Normalize features for display
    display_data = {
        'Nitrogen': min(features.get('Nitrogen', 0) / 200, 1),
        'Phosphorus': min(features.get('Phosphorus', 0) / 100, 1),
        'Potassium': min(features.get('Potassium', 0) / 200, 1),
        'Moisture': features.get('Moisture', 0),
        'Temperature': min(max(features.get('Temperature', 0), 0) / 50, 1),
        'Humidity': features.get('Humidity', 0) / 100
    }
    
    categories = list(display_data.keys())
    values = list(display_data.values())
    values.append(values[0])  # Close the polygon
    categories.append(categories[0])
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        fillcolor='rgba(99, 102, 241, 0.25)',
        line=dict(color='#6366f1', width=2),
        marker=dict(size=8, color='#6366f1'),
        name='Your Input'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickfont=dict(size=10),
                gridcolor='#e2e8f0'
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color='#334155')
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        showlegend=False,
        height=320,
        margin=dict(l=60, r=60, t=40, b=40),
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_shap_waterfall(shap_values: pd.Series, top_n: int = 10) -> go.Figure:
    """Create waterfall-style bar chart for SHAP values."""
    if shap_values is None or shap_values.empty:
        return None
    
    # Sort by absolute value and get top N
    sorted_idx = shap_values.abs().sort_values(ascending=True).tail(top_n).index
    values = [shap_values[f] for f in sorted_idx]
    features = list(sorted_idx)
    
    colors = ['#ef4444' if v < 0 else '#10b981' for v in values]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f'{v:+.3f}' for v in values],
        textposition='outside',
        textfont=dict(size=11)
    ))
    
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8", line_width=1)
    
    fig.update_layout(
        title=dict(text="Feature Impact (SHAP)", font=dict(size=16, color='#0f172a')),
        xaxis=dict(title="SHAP Value", showgrid=True, gridcolor='#e2e8f0', zeroline=False),
        yaxis=dict(title=""),
        height=380,
        margin=dict(l=10, r=80, t=50, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif")
    )
    
    return fig

def create_yield_comparison(predicted_yield: float) -> go.Figure:
    """Create yield comparison bar chart."""
    categories = ['Poor', 'Below Avg', 'Average', 'Good', 'Excellent', 'Your Prediction']
    values = [1.5, 2.5, 3.5, 4.5, 5.5, predicted_yield]
    colors = ['#fecaca', '#fed7aa', '#fde68a', '#bbf7d0', '#86efac', '#6366f1']
    
    fig = go.Figure(go.Bar(
        x=categories,
        y=values,
        marker=dict(color=colors, line=dict(width=0)),
        text=[f'{v:.1f}' for v in values],
        textposition='outside',
        textfont=dict(size=12)
    ))
    
    fig.update_layout(
        title=dict(text="Yield Comparison", font=dict(size=16, color='#0f172a')),
        yaxis=dict(title="Yield (units)", showgrid=True, gridcolor='#e2e8f0'),
        xaxis=dict(title=""),
        height=320,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif")
    )
    
    return fig

def create_agro_zone_map(predicted_zone: str) -> go.Figure:
    """Create interactive map showing agro-zones."""
    # Demo coordinates (replace with actual data)
    zone_data = pd.DataFrame({
        'Zone': ['Dry Zone', 'Semi-Arid Zone', 'Humid Zone', 'Wet Zone'],
        'Latitude': [26.5, 23.0, 18.5, 12.0],
        'Longitude': [73.0, 77.0, 76.0, 77.5],
        'Avg_Yield': [2.5, 3.2, 4.0, 4.8],
        'Rainfall': ['<500mm', '500-1000mm', '1000-2000mm', '>2000mm']
    })
    
    zone_data['Is_Current'] = zone_data['Zone'] == predicted_zone
    zone_data['Size'] = zone_data['Is_Current'].apply(lambda x: 35 if x else 20)
    
    color_map = {
        'Dry Zone': '#fbbf24',
        'Semi-Arid Zone': '#fb923c',
        'Humid Zone': '#34d399',
        'Wet Zone': '#60a5fa'
    }
    zone_data['Color'] = zone_data['Zone'].map(color_map)
    
    fig = px.scatter_mapbox(
        zone_data,
        lat='Latitude',
        lon='Longitude',
        size='Size',
        color='Zone',
        color_discrete_map=color_map,
        hover_name='Zone',
        hover_data={'Avg_Yield': True, 'Rainfall': True, 'Size': False, 'Latitude': False, 'Longitude': False},
        zoom=4,
        center={'lat': 20.5, 'lon': 78.0}
    )
    
    fig.update_layout(
        mapbox_style='carto-positron',
        height=400,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            yanchor="top", y=0.99,
            xanchor="left", x=0.01,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='#e2e8f0',
            borderwidth=1
        ),
        font=dict(family="Inter, sans-serif")
    )
    
    return fig

def create_counterfactual_chart(cf_df: pd.DataFrame) -> go.Figure:
    """Create bar chart for counterfactual improvements."""
    if cf_df is None or cf_df.empty:
        return None
    
    # Take top improvements
    positive = cf_df[cf_df['Improvement'] > 0].head(6)
    if positive.empty:
        return None
    
    labels = [f"{row['Feature']} ({row['Change']})" for _, row in positive.iterrows()]
    values = positive['Improvement'].tolist()
    
    colors = ['#10b981' if v > 0.1 else '#6ee7b7' for v in values]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f'+{v:.3f}' for v in values],
        textposition='outside'
    ))
    
    fig.update_layout(
        title=dict(text="Top Improvement Opportunities", font=dict(size=16, color='#0f172a')),
        xaxis=dict(title="Yield Improvement", showgrid=True, gridcolor='#e2e8f0'),
        yaxis=dict(title=""),
        height=280,
        margin=dict(l=10, r=70, t=50, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif")
    )
    
    return fig

# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    """Main application entry point."""
    
    # Load models
    models = load_all_models()
    
    # =========================================================================
    # HEADER
    # =========================================================================
    st.markdown("""
    <div class="main-header">
        <h1>🌾 AI Crop Advisor</h1>
        <p>Intelligent Crop Recommendation & Yield Prediction System</p>
        <div class="header-badge">
            ✨ Powered by Machine Learning • SHAP Explainability • Real-time Analytics
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # =========================================================================
    # SIDEBAR - INPUT PARAMETERS
    # =========================================================================
    with st.sidebar:
        st.markdown("## 🌱 Input Parameters")
        st.markdown("---")
        
        # Soil Nutrients Section
        st.markdown("### 🧪 Soil Nutrients")
        
        col1, col2 = st.columns(2)
        with col1:
            N = st.number_input(
                "Nitrogen (N)",
                min_value=0.0, max_value=500.0, value=50.0, step=5.0,
                help="Nitrogen content in kg/ha"
            )
            K = st.number_input(
                "Potassium (K)",
                min_value=0.0, max_value=500.0, value=40.0, step=5.0,
                help="Potassium content in kg/ha"
            )
        with col2:
            P = st.number_input(
                "Phosphorus (P)",
                min_value=0.0, max_value=300.0, value=30.0, step=2.0,
                help="Phosphorus content in kg/ha"
            )
            Moisture = st.number_input(
                "Moisture",
                min_value=0.0, max_value=1.0, value=0.3, step=0.01,
                format="%.2f",
                help="Soil moisture ratio (0-1)"
            )
        
        st.markdown("---")
        
        # Environmental Conditions Section
        st.markdown("### 🌡️ Environment")
        
        Temperature = st.slider(
            "Temperature (°C)",
            min_value=0.0, max_value=50.0, value=28.0, step=0.5,
            help="Average temperature in Celsius"
        )
        
        Humidity = st.slider(
            "Humidity (%)",
            min_value=0.0, max_value=100.0, value=65.0, step=1.0,
            help="Relative humidity percentage"
        )
        
        st.markdown("---")
        
        # Location & Soil Type Section
        st.markdown("### 📍 Location")
        
        # Get options from encoders
        soil_options = ["Unknown"]
        if models.get('le_soil') is not None:
            try:
                soil_options = list(models['le_soil'].classes_)
            except:
                pass
        
        state_options = ["Unknown"]
        if models.get('le_state') is not None:
            try:
                state_options = list(models['le_state'].classes_)
            except:
                pass
        
        soil_type = st.selectbox("Soil Type", options=soil_options)
        state = st.selectbox("State/Region", options=state_options)
        
        st.markdown("---")
        
        # Model Settings Section
        st.markdown("### ⚙️ Model Settings")
        
        model_choice = st.selectbox(
            "Classification Model",
            options=['LightGBM', 'ExtraTrees', 'CatBoost'],
            index=0,
            help="Select the ML model for crop prediction"
        )
        
        show_shap = st.checkbox("Show SHAP Explainability", value=True)
        show_counterfactuals = st.checkbox("Show Counterfactuals", value=True)
        
        st.markdown("---")
        
        # Predict Button
        predict_clicked = st.button(
            "🔮 Generate Predictions",
            use_container_width=True,
            type="primary"
        )
        
        st.markdown("---")
        st.caption("v2.0 • AI Crop Advisor")
    
    # =========================================================================
    # MAIN CONTENT AREA
    # =========================================================================
    
    if predict_clicked:
        # Show loading spinner
        with st.spinner("🔄 Analyzing your inputs..."):
            
            # -----------------------------------------------------------------
            # 1. FEATURE ENGINEERING
            # -----------------------------------------------------------------
            features = engineer_features(
                N, P, K, Moisture, Temperature, Humidity,
                models.get('norm_params', {'temp_min': 10.0, 'temp_max': 50.0})
            )
            
            # -----------------------------------------------------------------
            # 2. ENCODE CATEGORICAL VARIABLES
            # -----------------------------------------------------------------
            soil_code = 0
            if models.get('le_soil') is not None:
                try:
                    soil_code = int(models['le_soil'].transform([soil_type])[0])
                except:
                    pass
            
            state_code = 0
            if models.get('le_state') is not None:
                try:
                    state_code = int(models['le_state'].transform([state])[0])
                except:
                    pass
            
            # -----------------------------------------------------------------
            # 3. PREDICT AGRO-ZONE
            # -----------------------------------------------------------------
            zone_code, zone_label, agro_code = predict_agro_zone(features, models)
            
            # -----------------------------------------------------------------
            # 4. PREPARE MODEL INPUTS
            # -----------------------------------------------------------------
            X_class = prepare_classification_input(features, soil_code, state_code, agro_code, models)
            X_reg = prepare_regression_input(features, soil_code, state_code, agro_code, models)
            
            # -----------------------------------------------------------------
            # 5. MAKE PREDICTIONS
            # -----------------------------------------------------------------
            crop_name, confidence, proba, class_error = predict_crop(
                X_class, models, model_choice.lower()
            )
            predicted_yield, reg_error = predict_yield(X_reg, models)
            
            # -----------------------------------------------------------------
            # 6. COMPUTE SHAP VALUES
            # -----------------------------------------------------------------
            shap_values = None
            shap_error = None
            if show_shap:
                shap_values, _, shap_error = compute_shap_values(
                    X_reg, models.get('lgb_reg'), 'regression'
                )
            
            # -----------------------------------------------------------------
            # 7. RUN COUNTERFACTUAL ANALYSIS
            # -----------------------------------------------------------------
            cf_df = None
            cf_error = None
            if show_counterfactuals:
                cf_df, cf_error = run_counterfactual_analysis(X_reg, models)
            
            # -----------------------------------------------------------------
            # 8. GENERATE RECOMMENDATIONS
            # -----------------------------------------------------------------
            recommendations = generate_recommendations(
                shap_values, cf_df, features, predicted_yield, crop_name
            )
        
        # =====================================================================
        # DISPLAY RESULTS
        # =====================================================================
        
        st.markdown("## 📊 Prediction Results")
        
        # Row 1: Key Metrics
        col1, col2, col3 = st.columns([1, 1.5, 1])
        
        # Agro Zone Card
        with col1:
            zone_style = ZONE_STYLES.get(zone_label, ZONE_STYLES['Unknown'])
            st.markdown(f"""
            <div class="zone-card">
                <div class="zone-icon">{zone_style['icon']}</div>
                <div class="zone-name">{zone_label}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Crop Prediction Card
        with col2:
            st.markdown(f"""
            <div class="prediction-card">
                <h2>Recommended Crop</h2>
                <div class="crop-name">{crop_name.title()}</div>
                <div class="confidence">🎯 {confidence*100:.1f}% Confidence</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Yield Prediction Card
        with col3:
            st.markdown(f"""
            <div class="yield-card">
                <h2>Predicted Yield</h2>
                <div class="yield-value">{predicted_yield:.2f}</div>
                <div class="yield-unit">units/hectare</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show errors if any
        if class_error:
            st.error(f"❌ Classification Error: {class_error}")
        if reg_error:
            st.error(f"❌ Regression Error: {reg_error}")
        
        st.markdown("---")
        
        # =====================================================================
        # TABBED CONTENT
        # =====================================================================
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Analysis",
            "🔍 Explainability",
            "🎯 Optimization",
            "🗺️ Agro Zones",
            "📋 Summary"
        ])
        
        # -----------------------------------------------------------------
        # TAB 1: ANALYSIS
        # -----------------------------------------------------------------
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Input Feature Profile")
                radar_fig = create_feature_radar(features)
                st.plotly_chart(radar_fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Top Crop Predictions")
                if proba is not None:
                    crops_fig = create_top_crops_chart(proba, models.get('le_crop'))
                    if crops_fig:
                        st.plotly_chart(crops_fig, use_container_width=True)
                    else:
                        st.info("Could not generate predictions chart")
                else:
                    st.info("Probability data not available")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Prediction Confidence")
                gauge_fig = create_gauge_chart(confidence * 100, "Model Confidence")
                st.plotly_chart(gauge_fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Yield Benchmark")
                yield_fig = create_yield_comparison(predicted_yield)
                st.plotly_chart(yield_fig, use_container_width=True)
        
        # -----------------------------------------------------------------
        # TAB 2: EXPLAINABILITY (SHAP)
        # -----------------------------------------------------------------
        with tab2:
            st.markdown("### 🔍 SHAP Feature Importance")
            
            if not SHAP_AVAILABLE:
                st.warning("⚠️ SHAP library not installed. Run: `pip install shap`")
            elif shap_error:
                st.warning(f"⚠️ SHAP computation failed: {shap_error}")
            elif shap_values is None:
                st.info("SHAP values not computed. Enable 'Show SHAP Explainability' in settings.")
            else:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    shap_fig = create_shap_waterfall(shap_values)
                    if shap_fig:
                        st.plotly_chart(shap_fig, use_container_width=True)
                
                with col2:
                    st.markdown("#### Impact Summary")
                    
                    positive = shap_values[shap_values > 0].sort_values(ascending=False).head(3)
                    negative = shap_values[shap_values < 0].sort_values().head(3)
                    
                    if not positive.empty:
                        st.markdown("**🟢 Positive Drivers:**")
                        for feat, val in positive.items():
                            st.markdown(f"- `{feat}`: **+{val:.4f}**")
                    
                    if not negative.empty:
                        st.markdown("**🔴 Negative Factors:**")
                        for feat, val in negative.items():
                            st.markdown(f"- `{feat}`: **{val:.4f}**")
                
                # Full SHAP table
                st.markdown("#### All Feature Contributions")
                shap_df = shap_values.reset_index()
                shap_df.columns = ['Feature', 'SHAP Value']
                shap_df['Abs Impact'] = shap_df['SHAP Value'].abs()
                shap_df = shap_df.sort_values('Abs Impact', ascending=False)
                
                st.dataframe(
                    shap_df.style.background_gradient(subset=['SHAP Value'], cmap='RdYlGn', vmin=-0.5, vmax=0.5),
                    use_container_width=True,
                    hide_index=True
                )
        
        # -----------------------------------------------------------------
        # TAB 3: OPTIMIZATION (Counterfactuals)
        # -----------------------------------------------------------------
        with tab3:
            st.markdown("### 🎯 What-If Analysis")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### Feature Sensitivity")
                
                feature_to_vary = st.selectbox(
                    "Select feature to analyze:",
                    options=list(CONTROLLABLE_FEATURES.keys()),
                    key="sensitivity_feature"
                )
                
                change_pct = st.slider(
                    "Change (%)",
                    min_value=-50, max_value=50, value=0, step=5,
                    key="sensitivity_slider"
                )
                
                if change_pct != 0:
                    config = CONTROLLABLE_FEATURES[feature_to_vary]
                    original_val = features.get(feature_to_vary, 0)
                    new_val = original_val * (1 + change_pct / 100)
                    new_val = float(np.clip(new_val, config['min'], config['max']))
                    
                    # Create modified features
                    mod_features = features.copy()
                    mod_features[feature_to_vary] = new_val
                    
                    # Update interactions
                    mod_features['Moisture_x_N'] = mod_features.get('Moisture', 0) * mod_features.get('Nitrogen', 0)
                    mod_features['SoilFertility_x_Phosphorus'] = (
                        mod_features.get('Soil_Fertility_Index', 0) * mod_features.get('Phosphorus', 0)
                    )
                    
                    X_mod = prepare_regression_input(mod_features, soil_code, state_code, agro_code, models)
                    new_yield, _ = predict_yield(X_mod, models)
                    
                    delta = new_yield - predicted_yield
                    delta_pct = (delta / max(predicted_yield, 1e-6)) * 100
                    
                    card_class = "success-card" if delta > 0 else "warning-card" if delta < 0 else "info-card"
                    st.markdown(f"""
                    <div class="{card_class}">
                        <h4>{feature_to_vary}</h4>
                        <p>{original_val:.2f} → {new_val:.2f} {config['unit']}</p>
                        <h3>Yield: {predicted_yield:.2f} → {new_yield:.2f}</h3>
                        <p><strong>Change: {delta:+.3f} ({delta_pct:+.1f}%)</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("#### Top Improvements")
                
                if cf_error:
                    st.warning(f"⚠️ {cf_error}")
                elif cf_df is None or cf_df.empty:
                    st.info("No improvement opportunities found.")
                else:
                    cf_fig = create_counterfactual_chart(cf_df)
                    if cf_fig:
                        st.plotly_chart(cf_fig, use_container_width=True)
                    
                    # Show top recommendations
                    positive_cf = cf_df[cf_df['Improvement'] > 0].head(3)
                    for _, row in positive_cf.iterrows():
                        st.markdown(f"""
                        <div class="recommendation-item">
                            <strong>{row['Feature']}</strong>: {row['Original']} → {row['New Value']} {row['Unit']}<br>
                            <span style="color: #10b981;">+{row['Improvement']:.3f} yield ({row['Improvement %']:+.1f}%)</span>
                        </div>
                        """, unsafe_allow_html=True)
        
        # -----------------------------------------------------------------
        # TAB 4: AGRO ZONES
        # -----------------------------------------------------------------
        with tab4:
            st.markdown("### 🗺️ Agro-Zone Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                zone_map = create_agro_zone_map(zone_label)
                st.plotly_chart(zone_map, use_container_width=True)
            
            with col2:
                zone_style = ZONE_STYLES.get(zone_label, ZONE_STYLES['Unknown'])
                
                st.markdown(f"""
                <div class="info-card">
                    <div style="font-size: 3rem; margin-bottom: 0.5rem;">{zone_style['icon']}</div>
                    <h2 style="margin: 0;">{zone_label}</h2>
                    <p style="opacity: 0.9; margin-top: 0.5rem;">Your predicted agro-climatic zone</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Zone characteristics
                zone_info = {
                    'Dry Zone': {
                        'rainfall': '< 500mm annually',
                        'crops': 'Millets, Sorghum, Groundnut, Pulses',
                        'challenges': 'Water scarcity, high evaporation',
                        'tip': 'Focus on drought-resistant varieties'
                    },
                    'Semi-Arid Zone': {
                        'rainfall': '500-1000mm annually',
                        'crops': 'Cotton, Sunflower, Pulses, Oilseeds',
                        'challenges': 'Rainfall variability, dry spells',
                        'tip': 'Rainwater harvesting recommended'
                    },
                    'Humid Zone': {
                        'rainfall': '1000-2000mm annually',
                        'crops': 'Rice, Sugarcane, Vegetables, Fruits',
                        'challenges': 'Pest pressure, disease management',
                        'tip': 'Good drainage is essential'
                    },
                    'Wet Zone': {
                        'rainfall': '> 2000mm annually',
                        'crops': 'Rice, Tea, Spices, Rubber',
                        'challenges': 'Waterlogging, floods, soil erosion',
                        'tip': 'Raised bed cultivation helps'
                    }
                }
                
                if zone_label in zone_info:
                    info = zone_info[zone_label]
                    st.markdown(f"""
                    #### Zone Characteristics
                    
                    🌧️ **Rainfall**: {info['rainfall']}
                    
                    🌱 **Suitable Crops**: {info['crops']}
                    
                    ⚠️ **Challenges**: {info['challenges']}
                    
                    💡 **Tip**: {info['tip']}
                    """)
        
        # -----------------------------------------------------------------
        # TAB 5: SUMMARY & RECOMMENDATIONS
        # -----------------------------------------------------------------
        with tab5:
            st.markdown("### 📋 Actionable Recommendations")
            
            for rec in recommendations:
                rec_class = {
                    'positive': 'recommendation-item',
                    'warning': 'recommendation-item warning',
                    'info': 'recommendation-item info'
                }.get(rec['type'], 'recommendation-item')
                
                st.markdown(f"""
                <div class="{rec_class}">
                    {rec['text']}
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Summary Table
            st.markdown("### 📝 Full Summary")
            
            summary_data = {
                'Category': ['Nitrogen', 'Phosphorus', 'Potassium', 'Moisture', 
                           'Temperature', 'Humidity', 'Soil Type', 'State',
                           'Agro Zone', 'Recommended Crop', 'Confidence', 'Predicted Yield'],
                'Value': [f"{N:.1f} kg/ha", f"{P:.1f} kg/ha", f"{K:.1f} kg/ha", 
                         f"{Moisture:.2f}", f"{Temperature:.1f}°C", f"{Humidity:.1f}%",
                         soil_type, state, zone_label, crop_name.title(),
                         f"{confidence*100:.1f}%", f"{predicted_yield:.2f} units"]
            }
            
            summary_df = pd.DataFrame(summary_data)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("#### Export Options")
                
                # CSV Download
                csv_data = summary_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download CSV",
                    data=csv_data,
                    file_name=f"crop_prediction_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                # HTML Report
                html_report = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <title>Crop Prediction Report</title>
                    <style>
                        body {{ font-family: Arial, sans-serif; margin: 40px; }}
                        h1 {{ color: #1e3a5f; }}
                        .card {{ background: #f8f9fa; padding: 20px; border-radius: 10px; margin: 20px 0; }}
                        table {{ width: 100%; border-collapse: collapse; }}
                        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
                        th {{ background: #1e3a5f; color: white; }}
                        .highlight {{ color: #059669; font-weight: bold; }}
                    </style>
                </head>
                <body>
                    <h1>🌾 AI Crop Advisor Report</h1>
                    <p>Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    
                    <div class="card">
                        <h2>Prediction Results</h2>
                        <p><strong>Recommended Crop:</strong> <span class="highlight">{crop_name.title()}</span></p>
                        <p><strong>Confidence:</strong> {confidence*100:.1f}%</p>
                        <p><strong>Predicted Yield:</strong> {predicted_yield:.2f} units/hectare</p>
                        <p><strong>Agro Zone:</strong> {zone_label}</p>
                    </div>
                    
                    <h2>Input Parameters</h2>
                    {summary_df.to_html(index=False)}
                    
                    <h2>Recommendations</h2>
                    <ul>
                    {''.join([f"<li>{rec['text']}</li>" for rec in recommendations])}
                    </ul>
                    
                    <p style="color: #666; margin-top: 40px;">
                        Report generated by AI Crop Advisor v2.0
                    </p>
                </body>
                </html>
                """
                
                st.download_button(
                    "📄 Download HTML Report",
                    data=html_report.encode('utf-8'),
                    file_name=f"crop_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                    mime="text/html",
                    use_container_width=True
                )
                
                # Log prediction
                if st.button("💾 Save to History", use_container_width=True):
                    inputs = {
                        'Nitrogen': N, 'Phosphorus': P, 'Potassium': K,
                        'Moisture': Moisture, 'Temperature': Temperature,
                        'Humidity': Humidity, 'Soil_Type': soil_type, 'State': state
                    }
                    predictions = {
                        'Agro_Zone': zone_label,
                        'Predicted_Crop': crop_name,
                        'Confidence': round(confidence, 4),
                        'Predicted_Yield': round(predicted_yield, 3)
                    }
                    
                    if log_prediction(inputs, predictions, recommendations):
                        st.success("✅ Saved to prediction history!")
                    else:
                        st.error("Failed to save prediction")
    
    else:
        # =====================================================================
        # WELCOME SCREEN (no prediction yet)
        # =====================================================================
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem;">
            <h2 style="color: #334155;">👈 Enter parameters in the sidebar</h2>
            <p style="font-size: 1.2rem; color: #64748b; max-width: 600px; margin: 1rem auto;">
                Configure your soil nutrients, environmental conditions, and location,
                then click <strong>"Generate Predictions"</strong> to receive AI-powered recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature cards
        st.markdown("### ✨ Features")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <div class="icon">🌾</div>
                <h3>Crop Prediction</h3>
                <p>AI recommends the best crop based on your soil and climate conditions</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <div class="icon">📈</div>
                <h3>Yield Estimation</h3>
                <p>Predict expected yield using advanced regression models</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="feature-card">
                <div class="icon">🔍</div>
                <h3>Explainability</h3>
                <p>Understand predictions with SHAP feature importance analysis</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="feature-card">
                <div class="icon">🎯</div>
                <h3>Optimization</h3>
                <p>Get actionable suggestions to maximize your yield potential</p>
            </div>
            """, unsafe_allow_html=True)
    
    # =========================================================================
    # PREDICTION HISTORY SECTION
    # =========================================================================
    st.markdown("---")
    
    with st.expander("📊 Prediction History & Analytics"):
        log_file = DATA_LOG_DIR / "prediction_log.csv"
        
        if log_file.exists():
            try:
                logs_df = pd.read_csv(log_file)
                
                if not logs_df.empty:
                    col1, col2, col3 = st.columns([1, 1, 1])
                    
                    with col1:
                        st.metric("Total Predictions", len(logs_df))
                    
                    with col2:
                        if 'Predicted_Yield' in logs_df.columns:
                            avg_yield = logs_df['Predicted_Yield'].mean()
                            st.metric("Avg Predicted Yield", f"{avg_yield:.2f}")
                    
                    with col3:
                        if 'Predicted_Crop' in logs_df.columns:
                            top_crop = logs_df['Predicted_Crop'].mode()
                            if not top_crop.empty:
                                st.metric("Most Recommended", top_crop.iloc[0].title())
                    
                    st.markdown("#### Recent Predictions")
                    st.dataframe(logs_df.tail(10), use_container_width=True, hide_index=True)
                    
                    # Download all logs
                    st.download_button(
                        "📥 Download Full History",
                        data=logs_df.to_csv(index=False).encode('utf-8'),
                        file_name="prediction_history.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No predictions logged yet.")
            except Exception as e:
                st.warning(f"Could not load history: {e}")
        else:
            st.info("No prediction history yet. Make predictions to build your history!")
    
    # =========================================================================
    # MODEL STATUS SECTION
    # =========================================================================
    with st.expander("ℹ️ System Status"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Model Status")
            
            status_items = [
                ("LightGBM Classifier", models.get('lgb_class') is not None),
                ("ExtraTrees Classifier", models.get('et_class') is not None),
                ("CatBoost Classifier", models.get('cb_class') is not None),
                ("LightGBM Regressor", models.get('lgb_reg') is not None),
                ("KMeans Clustering", models.get('kmeans') is not None),
                ("SHAP Available", SHAP_AVAILABLE),
            ]
            
            for name, status in status_items:
                icon = "✅" if status else "❌"
                st.markdown(f"{icon} {name}")
        
        with col2:
            st.markdown("#### Encoder Status")
            
            encoder_items = [
                ("Crop Encoder", models.get('le_crop') is not None),
                ("Soil Encoder", models.get('le_soil') is not None),
                ("State Encoder", models.get('le_state') is not None),
                ("Agro Zone Encoder", models.get('le_agro') is not None),
                ("Preprocessing Pipeline", models.get('class_preproc') is not None),
            ]
            
            for name, status in encoder_items:
                icon = "✅" if status else "❌"
                st.markdown(f"{icon} {name}")
    
    # =========================================================================
    # FOOTER
    # =========================================================================
    st.markdown("""
    <div class="footer">
        <p>🌾 <strong>AI Crop Advisor</strong> v2.0</p>
        <p>Powered by LightGBM, ExtraTrees, CatBoost • SHAP Explainability</p>
        <p>Built with ❤️ using Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# RUN APPLICATION
# =============================================================================
if __name__ == "__main__":
    main()