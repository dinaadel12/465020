import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pickle
import math
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# 1. PAGE CONFIG & THEME
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI-Driven Ground Station System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #0d1233 50%, #10163f 100%);
        color: #e0e7ff;
        font-family: 'Segoe UI', sans-serif;
    }
    h1, h2, h3, h4 { color: #00d4ff !important; font-weight: 700; }
    [data-testid="stSidebar"] {
        background: #0f1535;
        border-right: 2px solid #1e3a8a;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p { color: #e0e7ff !important; }
    [data-testid="stMetric"] {
        background: rgba(30, 58, 138, 0.3);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #1e3a8a;
    }
    [data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.85rem; }
    [data-testid="stMetricValue"] { color: #00d4ff !important; font-size: 1.8rem; font-weight: bold; }
    .stButton > button {
        background: linear-gradient(90deg, #dc2626 0%, #991b1b 100%);
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 0.8rem 2rem;
        font-weight: bold;
        font-size: 1.1rem;
        width: 100%;
    }
    hr { border-color: #1e3a8a; margin: 2rem 0; }
    .alert-banner {
        background: linear-gradient(90deg, #7f1d1d 0%, #dc2626 50%, #7f1d1d 100%);
        border: 2px solid #ff4444;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 15px 0;
        box-shadow: 0 0 30px rgba(255, 68, 68, 0.4);
        animation: alert-pulse 1.5s infinite;
    }
    .alert-banner h2 { color: #ffffff !important; margin: 0; font-size: 2rem; }
    @keyframes alert-pulse {
        0%, 100% { box-shadow: 0 0 30px rgba(255, 68, 68, 0.4); }
        50% { box-shadow: 0 0 50px rgba(255, 68, 68, 0.8); }
    }
    .panel-card {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1117 100%);
        border: 1px solid #1e3a8a;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    .panel-header {
        color: #00d4ff;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 15px;
        padding-bottom: 10px;
        border-bottom: 1px solid #1e3a8a;
    }
    .status-healthy { color: #00ff88; text-shadow: 0 0 15px rgba(0, 255, 136, 0.5); font-weight: 700; }
    .status-anomaly { color: #ff4444; text-shadow: 0 0 15px rgba(255, 68, 68, 0.5); font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# 2. CONSTANTS (From channels.csv - REAL DATA)
# ═════════════════════════════════════════════════════════════════════════════
WINDOW = 64
N_CHANNELS = 76
DEVICE = torch.device('cpu')
DETECTION_THRESHOLD = 2.22

# Subsystem mapping from channels.csv (ONLY the 4 subsystems in the data)
SUBSYSTEM_CHANNELS = {
    'subsystem_1': list(range(0, 11)) + [61, 62, 63, 67, 68, 69],
    'subsystem_3': list(range(53, 56)) + list(range(70, 77)),
    'subsystem_5': list(range(41, 47)),
    'subsystem_6': list(range(12, 41)) + list(range(47, 53)) + list(range(57, 67)),
}

SUBSYSTEM_NAMES = {
    'subsystem_1': 'Subsystem 1',
    'subsystem_3': 'Subsystem 3',
    'subsystem_5': 'Subsystem 5',
    'subsystem_6': 'Subsystem 6',
}

SUBSYSTEM_COLORS = {
    'subsystem_1': '#00d4ff',
    'subsystem_3': '#00ff88',
    'subsystem_5': '#ffaa00',
    'subsystem_6': '#ff6b6b',
}

# ════════════════════════════════════════════════════════════════════════════
# 3. TRANSFORMER AUTOENCODER (EXACT FROM NOTEBOOK)
# ═════════════════════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerAE(nn.Module):
    def __init__(self, n_features=76, d_model=128, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.output_proj = nn.Linear(d_model, n_features)
        self.pos_enc = PositionalEncoding(d_model, dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model))

        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model)
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(
            dec_layer, num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model))

    def forward(self, x):
        x_proj = self.pos_enc(self.input_proj(x))
        enc_out = self.encoder(x_proj)
        bottled = self.bottleneck(enc_out)
        dec_out = self.decoder(x_proj, bottled)
        return self.output_proj(dec_out)

    def get_embedding(self, x):
        x_proj = self.pos_enc(self.input_proj(x))
        enc_out = self.encoder(x_proj)
        bottled = self.bottleneck(enc_out)
        return bottled.mean(dim=1)


# ═════════════════════════════════════════════════════════════════════════════
# 4. LOAD MODELS (Detection + Diagnosis)
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_all_models():
    """Load Transformer AE (detection) and Random Forest (diagnosis)"""
    model = None
    clf = None
    le = None

    # Load Transformer AE
    if os.path.exists('transformer_best.pt'):
        model = TransformerAE(n_features=N_CHANNELS).to(DEVICE)
        model.load_state_dict(torch.load('transformer_best.pt', map_location=DEVICE))
        model.eval()

    # Load Random Forest classifier
    if os.path.exists('diagnosis_subsystem_clf.pkl'):
        with open('diagnosis_subsystem_clf.pkl', 'rb') as f:
            clf = pickle.load(f)

    # Load Label Encoder
    if os.path.exists('diagnosis_subsystem_le.pkl'):
        with open('diagnosis_subsystem_le.pkl', 'rb') as f:
            le = pickle.load(f)

    return model, clf, le


# ═════════════════════════════════════════════════════════════════════════════
# 5. DETECTION FUNCTION
# ═════════════════════════════════════════════════════════════════════════════
def run_detection(model, window_data, threshold=DETECTION_THRESHOLD):
    """Run Transformer Autoencoder to detect anomalies"""
    if model is None:
        recon_err = np.random.uniform(0.5, 3.5)
        is_anomaly = recon_err > threshold
        confidence = min(95.0, max(50.0, (recon_err / threshold) * 60))
        return recon_err, is_anomaly, confidence, None

    x = torch.tensor(window_data, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(x)
        recon_err = ((output - x) ** 2).mean().item()
        emb = model.get_embedding(x).cpu().numpy()

    is_anomaly = recon_err > threshold
    confidence = min(98.0, max(55.0, (recon_err / threshold) * 65))
    return recon_err, is_anomaly, confidence, emb


# ═════════════════════════════════════════════════════════════════════════════
# 6. DIAGNOSIS FUNCTION (Random Forest)
# ═════════════════════════════════════════════════════════════════════════════
def run_diagnosis(clf, le, embedding, window_data):
    """Run Random Forest to predict affected subsystem"""
    if clf is None or le is None or embedding is None:
        return None, 0.0

    # Build features (same as notebook: 8 statistical features)
    features = np.array([
        window_data.mean(),
        window_data.std(),
        window_data.max(),
        window_data.min(),
        window_data.max() - window_data.min(),
        np.diff(window_data, axis=0).mean(),
        np.diff(window_data, axis=0).std(),
        np.abs(np.diff(window_data, axis=0)).max(),
    ]).reshape(1, -1)

    # Predict
    proba = clf.predict_proba(features)[0]
    sub_idx = proba.argmax()
    predicted_subsystem = le.classes_[sub_idx]
    diagnosis_confidence = float(proba[sub_idx]) * 100

    return predicted_subsystem, diagnosis_confidence


# ═════════════════════════════════════════════════════════════════════════════
# 7. HEADER
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='text-align: center; padding: 20px 0; border-bottom: 2px solid #1e3a8a; margin-bottom: 20px;'>
    <div style='font-size: 0.75rem; color: #94a3b8; letter-spacing: 3px; margin-bottom: 10px;'>
        EUROPEAN SPACE AGENCY · MISSION CONTROL
    </div>
    <h1 style='font-size: 2.5rem; margin: 0; color: #00d4ff !important; letter-spacing: 2px;'>
        🛰️ AI-DRIVEN GROUND STATION SYSTEM
    </h1>
    <div style='font-size: 1rem; color: #e0e7ff; margin-top: 10px; letter-spacing: 1px;'>
        Satellite Health Monitoring · Anomaly Detection · Fault Diagnosis
    </div>
    <div style='font-size: 0.85rem; color: #94a3b8; margin-top: 8px;'>
        ESA Mission-1 Dataset · 76 Telemetry Channels · Transformer AE + Random Forest
    </div>
</div>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# 8. SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 15px 0; border-bottom: 1px solid #1e3a8a; margin-bottom: 15px;'>
        <div style='color: #00d4ff; font-size: 0.8rem; letter-spacing: 2px;'>
            OPERATOR CONSOLE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**📡 Mission Configuration**")
    operation_mode = st.radio(
        "Operation Mode",
        ["🔄 Live Simulation", "📁 Upload Telemetry"],
        index=0
    )

    st.markdown("---")
    st.markdown("**🔧 Anomaly Injection (Testing)**")
    inject_anomaly = st.toggle("Inject Test Anomaly", value=False)

    anomaly_subsystem = None
    if inject_anomaly:
        anomaly_subsystem = st.selectbox(
            "Target Subsystem",
            ['subsystem_1', 'subsystem_3', 'subsystem_5', 'subsystem_6'],
            format_func=lambda x: f"{SUBSYSTEM_NAMES[x]}"
        )

    st.markdown("---")
    st.markdown("**⚙️ Detection Parameters**")
    threshold = st.slider(
        "Detection Threshold",
        min_value=0.5, max_value=5.0,
        value=DETECTION_THRESHOLD, step=0.1
    )

    st.markdown("---")

    # Load models
    model, clf, le = load_all_models()
    models_loaded = model is not None and clf is not None and le is not None

    if models_loaded:
        st.success("✅ AI Models Loaded")
        st.markdown(f"""
        <div style='font-size: 0.75rem; color: #94a3b8;'>
            • Detection: Transformer AE<br>
            • Diagnosis: Random Forest<br>
            • Classes: {list(le.classes_)}<br>
            • Detection F1: 0.4435<br>
            • Diagnosis Macro F1: 0.7465
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("️ Demo Mode (Models not found)")

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 0.7rem; color: #5a6378; text-align: center;'>
        ESA Mission-1 Dataset<br>
        76 Channels · Window: 64 · Stride: 16
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# 9. MAIN DASHBOARD - RUN ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
# Generate or load telemetry
# ── Generate or Load Telemetry ────────────────────────────────
if operation_mode == "🔄 Live Simulation":
    np.random.seed(int(datetime.now().timestamp()) % 10000)
    window_data = np.zeros((WINDOW, N_CHANNELS), dtype=np.float32)
    t = np.linspace(0, 4 * np.pi, WINDOW)

    for ch in range(N_CHANNELS):
        freq      = 0.5 + (ch % 10) * 0.1
        phase     = ch * 0.2
        amplitude = 0.3 + (ch % 5) * 0.1
        window_data[:, ch]  = amplitude * np.sin(freq * t + phase)
        window_data[:, ch] += np.random.randn(WINDOW) * 0.05

    if inject_anomaly and anomaly_subsystem:
        channels    = SUBSYSTEM_CHANNELS.get(anomaly_subsystem, [])
        affected    = channels[:5] if channels else [0]
        spike_start = WINDOW // 3
        spike_end   = spike_start + 15
        for ch in affected:
            window_data[spike_start:spike_end, ch] += np.random.uniform(2.5, 4.0)

else:  # 📁 Upload Telemetry
    uploaded = st.file_uploader("Upload Telemetry CSV", type=['csv'])

    if uploaded is not None:
        df = pd.read_csv(uploaded, header=None)
        st.write(f"📊 Shape: {df.shape}")

        # حالة 1: window واحدة (64, 76)
        if df.shape[0] >= WINDOW and df.shape[1] >= N_CHANNELS:
            window_data = df.values[:WINDOW, :N_CHANNELS].astype(np.float32)
            st.success(f"✅ Single window loaded: {window_data.shape}")

        # حالة 2: ملف مفلطح مع label (100, 4865)
        elif df.shape[1] == WINDOW * N_CHANNELS + 1:
            idx         = st.slider("Select window", 0, len(df)-1, 0)
            row         = df.iloc[idx, 1:].values.astype(np.float32)
            window_data = row.reshape(WINDOW, N_CHANNELS)
            label       = int(df.iloc[idx, 0])
            st.info(f"Window {idx} — Label: {'🔴 Anomaly' if label==1 else '🟢 Normal'}")

        # حالة 3: ملف مفلطح من غير label (100, 4864)
        elif df.shape[1] == WINDOW * N_CHANNELS:
            idx         = st.slider("Select window", 0, len(df)-1, 0)
            row         = df.iloc[idx].values.astype(np.float32)
            window_data = row.reshape(WINDOW, N_CHANNELS)

        else:
            st.error(f"❌ Invalid shape: {df.shape}")
            st.info(f"Expected: ({WINDOW}, {N_CHANNELS}) or (N, {WINDOW*N_CHANNELS})")
            st.stop()

    else:
        st.info("📁 Please upload a telemetry CSV file")
        st.stop()

# ═════════════════════════════════════════════════════════════════════════════
# 10. RUN DETECTION + DIAGNOSIS
# ═════════════════════════════════════════════════════════════════════════════
# Step 1: Detection
recon_err, is_anomaly, confidence, embedding = run_detection(
    model, window_data, threshold
)

# Step 2: Diagnosis (only if anomaly detected)
predicted_subsystem = None
diagnosis_confidence = 0.0
if is_anomaly:
    predicted_subsystem, diagnosis_confidence = run_diagnosis(
        clf, le, embedding, window_data
    )

# ═════════════════════════════════════════════════════════════════════════════
# 11. TOP STATUS BAR
# ═════════════════════════════════════════════════════════════════════════════
col_sat, col_state, col_time = st.columns([2, 2, 1])

with col_sat:
    sat_status = "🟢 NOMINAL" if not is_anomaly else "🔴 ANOMALY DETECTED"
    sat_class = "status-healthy" if not is_anomaly else "status-anomaly"
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Satellite Status</div>
        <div class='{sat_class}' style='font-size: 1.5rem;'>{sat_status}</div>
    </div>
    """, unsafe_allow_html=True)

with col_state:
    state_text = "Normal Operations" if not is_anomaly else "Fault Investigation Active"
    state_class = "status-healthy" if not is_anomaly else "status-anomaly"
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>System State</div>
        <div class='{state_class}' style='font-size: 1.3rem;'>{state_text}</div>
    </div>
    """, unsafe_allow_html=True)

with col_time:
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Mission Time (UTC)</div>
        <div style='color: #e0e7ff; font-size: 1.3rem; font-weight: 700; font-family: monospace;'>
            {datetime.now().strftime('%H:%M:%S')}
        </div>
        <div style='color: #94a3b8; font-size: 0.75rem;'>
            {datetime.now().strftime('%Y-%m-%d')}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ANOMALY ALERT BANNER
if is_anomaly:
    st.markdown(f"""
    <div class='alert-banner'>
        <h2> ANOMALY DETECTED</h2>
        <p>Reconstruction Error: {recon_err:.4f} | Threshold: {threshold:.4f} | 
           Confidence: {confidence:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — REAL-TIME ANOMALY DETECTION
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='color: #00d4ff; font-size: 0.85rem; letter-spacing: 2px; margin: 25px 0 15px 0;'>
    ▌ SECTION 1 — REAL-TIME ANOMALY DETECTION
</div>
""", unsafe_allow_html=True)

col_det1, col_det2, col_det3, col_det4 = st.columns(4)

with col_det1:
    det_result = "🟢 NORMAL" if not is_anomaly else "🔴 ANOMALY"
    det_class = "status-healthy" if not is_anomaly else "status-anomaly"
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Detection Result</div>
        <div class='{det_class}' style='font-size: 1.8rem;'>{det_result}</div>
    </div>
    """, unsafe_allow_html=True)

with col_det2:
    err_color = "#ff4444" if recon_err > threshold else "#00ff88"
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Reconstruction Error</div>
        <div style='color: {err_color}; font-size: 2rem; font-weight: 700;'>
            {recon_err:.4f}
        </div>
        <div style='color: #94a3b8; font-size: 0.75rem;'>
            Threshold: {threshold:.4f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_det3:
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Detection Time</div>
        <div style='color: #e0e7ff; font-size: 1.3rem; font-weight: 700; font-family: monospace;'>
            {datetime.now().strftime('%H:%M:%S')}
        </div>
        <div style='color: #94a3b8; font-size: 0.75rem;'>
            UTC · Window {WINDOW}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_det4:
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Detection Confidence</div>
        <div style='color: #00d4ff; font-size: 2rem; font-weight: 700;'>
            {confidence:.1f}%
        </div>
        <div style='color: #94a3b8; font-size: 0.75rem;'>
            Transformer Autoencoder
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FAULT DIAGNOSIS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='color: #00d4ff; font-size: 0.85rem; letter-spacing: 2px; margin: 25px 0 15px 0;'>
    ▌ SECTION 2 — FAULT DIAGNOSIS
</div>
""", unsafe_allow_html=True)

if is_anomaly and predicted_subsystem:
    sub_color = SUBSYSTEM_COLORS.get(predicted_subsystem, '#ff4444')
    st.markdown(f"""
    <div class='panel-card' style='border: 2px solid {sub_color}; 
         box-shadow: 0 0 30px {sub_color}40;'>
        <div class='panel-header' style='color: {sub_color};'>
            🎯 DIAGNOSIS RESULT — Random Forest Classifier
        </div>
        <div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px;'>
            <div>
                <div style='color: #94a3b8; font-size: 0.75rem; letter-spacing: 1px;'>
                    PREDICTED SUBSYSTEM
                </div>
                <div style='color: {sub_color}; font-size: 1.8rem; font-weight: 700; margin-top: 8px;'>
                    {SUBSYSTEM_NAMES[predicted_subsystem]}
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.75rem; letter-spacing: 1px;'>
                    DIAGNOSIS CONFIDENCE
                </div>
                <div style='color: #00ff88; font-size: 1.8rem; font-weight: 700; margin-top: 8px;'>
                    {diagnosis_confidence:.1f}%
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.75rem; letter-spacing: 1px;'>
                    MODEL
                </div>
                <div style='color: #e0e7ff; font-size: 1.3rem; font-weight: 700; margin-top: 8px;'>
                    Random Forest
                </div>
                <div style='color: #94a3b8; font-size: 0.75rem;'>
                    Macro F1: 0.7465
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class='panel-card' style='border: 2px solid #00ff88;'>
        <div class='panel-header' style='color: #00ff88;'>
            ✅ DIAGNOSIS — No Fault Detected
        </div>
        <div style='text-align: center; padding: 20px;'>
            <div style='color: #00ff88; font-size: 1.5rem; font-weight: 700;'>
                All Subsystems Operating Normally
            </div>
            <div style='color: #94a3b8; font-size: 0.85rem; margin-top: 10px;'>
                No anomaly detected · Diagnosis module on standby
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — TELEMETRY MONITORING
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='color: #00d4ff; font-size: 0.85rem; letter-spacing: 2px; margin: 25px 0 15px 0;'>
    ▌ SECTION 3 — TELEMETRY MONITORING
</div>
""", unsafe_allow_html=True)

col_chart, col_select = st.columns([3, 1])

with col_select:
    selected_channel = st.selectbox(
        "Select Channel",
        range(N_CHANNELS),
        format_func=lambda x: f"Channel {x + 1}",
        key='channel_selector'
    )

    ch_subsystem = None
    for sub, channels in SUBSYSTEM_CHANNELS.items():
        if selected_channel in channels:
            ch_subsystem = sub
            break

    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Channel Info</div>
        <div style='color: #e0e7ff; margin: 8px 0;'>
            <b>Channel:</b> {selected_channel + 1}
        </div>
        <div style='color: #e0e7ff; margin: 8px 0;'>
            <b>Subsystem:</b> {SUBSYSTEM_NAMES.get(ch_subsystem, 'N/A') if ch_subsystem else 'N/A'}
        </div>
        <div style='color: #00d4ff; font-size: 1.3rem; font-weight: 700; margin-top: 10px;'>
            Current: {window_data[-1, selected_channel]:.4f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_chart:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=window_data[:, selected_channel],
        name=f'Channel {selected_channel + 1}',
        line=dict(color='#00d4ff', width=2),
        mode='lines',
        fill='tozeroy',
        fillcolor='rgba(0, 212, 255, 0.1)'
    ))

    if is_anomaly and ch_subsystem == predicted_subsystem:
        mean_val = np.mean(window_data[:, selected_channel])
        std_val = np.std(window_data[:, selected_channel])
        anomaly_mask = np.abs(window_data[:, selected_channel] - mean_val) > 2 * std_val

        if anomaly_mask.any():
            anomaly_indices = np.where(anomaly_mask)[0]
            start_idx = max(0, anomaly_indices[0] - 2)
            end_idx = min(WINDOW, anomaly_indices[-1] + 2)

            fig.add_vrect(
                x0=start_idx, x1=end_idx,
                fillcolor="rgba(255, 68, 68, 0.3)",
                line_width=0,
                annotation_text="ANOMALY",
                annotation_position="top left",
                annotation_font_color="#ff4444"
            )

    fig.update_layout(
        title=dict(
            text=f'Telemetry — Channel {selected_channel + 1}',
            font=dict(color='#e0e7ff', size=14)
        ),
        paper_bgcolor='#0d1117',
        plot_bgcolor='#0a0e1a',
        font=dict(color='#94a3b8'),
        xaxis=dict(title='Time Steps', gridcolor='#1e3a8a', zerolinecolor='#1e3a8a'),
        yaxis=dict(title='Normalized Value', gridcolor='#1e3a8a', zerolinecolor='#1e3a8a'),
        height=350,
        margin=dict(l=50, r=20, t=50, b=50),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SATELLITE SUBSYSTEM STATUS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='color: #00d4ff; font-size: 0.85rem; letter-spacing: 2px; margin: 25px 0 15px 0;'>
    ▌ SECTION 4 — SATELLITE SUBSYSTEM STATUS
</div>
""", unsafe_allow_html=True)

sub_cols = st.columns(4)
for idx, sub_id in enumerate(['subsystem_1', 'subsystem_3', 'subsystem_5', 'subsystem_6']):
    with sub_cols[idx]:
        is_fault = (is_anomaly and predicted_subsystem == sub_id)
        status_icon = " FAULT" if is_fault else "🟢 HEALTHY"
        status_color = "#ff4444" if is_fault else "#00ff88"
        n_channels = len(SUBSYSTEM_CHANNELS[sub_id])

        st.markdown(f"""
        <div class='panel-card' style='border: 2px solid {status_color};'>
            <div style='color: {SUBSYSTEM_COLORS[sub_id]}; font-size: 0.75rem; 
                        letter-spacing: 2px; margin-bottom: 10px;'>
                {SUBSYSTEM_NAMES[sub_id].upper()}
            </div>
            <div style='color: {status_color}; font-size: 1.3rem; font-weight: 700; 
                        margin-bottom: 10px;'>
                {status_icon}
            </div>
            <div style='color: #94a3b8; font-size: 0.75rem;'>
                {n_channels} channels monitored
            </div>
        </div>
        """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — AI RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='color: #00d4ff; font-size: 0.85rem; letter-spacing: 2px; margin: 25px 0 15px 0;'>
    ▌ SECTION 5 — AI RESULTS SUMMARY
</div>
""", unsafe_allow_html=True)

ai_col1, ai_col2 = st.columns(2)

with ai_col1:
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Detection Model</div>
        <div style='color: #00d4ff; font-size: 1.3rem; font-weight: 700; margin-bottom: 15px;'>
            Transformer Autoencoder
        </div>
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 15px;'>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    F1 SCORE
                </div>
                <div style='color: #00ff88; font-size: 1.5rem; font-weight: 700;'>
                    0.4435
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    AUC-ROC
                </div>
                <div style='color: #00ff88; font-size: 1.5rem; font-weight: 700;'>
                    0.6420
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    PARAMETERS
                </div>
                <div style='color: #e0e7ff; font-size: 1.2rem; font-weight: 700;'>
                    1,888,140
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    THRESHOLD
                </div>
                <div style='color: #e0e7ff; font-size: 1.2rem; font-weight: 700;'>
                    {DETECTION_THRESHOLD:.4f}
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with ai_col2:
    st.markdown(f"""
    <div class='panel-card'>
        <div class='panel-header'>Diagnosis Model</div>
        <div style='color: #ffaa00; font-size: 1.3rem; font-weight: 700; margin-bottom: 15px;'>
            Random Forest Classifier
        </div>
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 15px;'>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    MACRO F1
                </div>
                <div style='color: #00ff88; font-size: 1.5rem; font-weight: 700;'>
                    0.7465
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    MICRO F1
                </div>
                <div style='color: #00ff88; font-size: 1.5rem; font-weight: 700;'>
                    0.9767
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    TELEMETRY CHANNELS
                </div>
                <div style='color: #e0e7ff; font-size: 1.5rem; font-weight: 700;'>
                    76
                </div>
            </div>
            <div>
                <div style='color: #94a3b8; font-size: 0.7rem; letter-spacing: 1px;'>
                    WINDOW / STRIDE
                </div>
                <div style='color: #e0e7ff; font-size: 1.2rem; font-weight: 700;'>
                    {WINDOW} / 16
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; padding: 20px 0; color: #5a6378; font-size: 0.75rem;'>
    <div style='letter-spacing: 2px; margin-bottom: 8px;'>
        AI-DRIVEN GROUND STATION SYSTEM · ESA MISSION-1
    </div>
    <div>
        Transformer Autoencoder Detection · Random Forest Diagnosis · 
        76 Telemetry Channels · Real-time Monitoring
    </div>
    <div style='margin-top: 8px; font-family: monospace;'>
        System Status: OPERATIONAL · Last Sync: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC
    </div>
</div>
""", unsafe_allow_html=True)