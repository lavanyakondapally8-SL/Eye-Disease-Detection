import streamlit as st
import numpy as np
import json
import os
from PIL import Image

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Eye Disease Detector",
    page_icon="👁️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background: #0a0e1a; }
.block-container { padding-top: 2rem; max-width: 800px; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4ff, #7b2fff, #ff6b6b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.3rem;
}

.hero-sub {
    color: #8892a4;
    font-size: 1rem;
    font-weight: 300;
    letter-spacing: 0.05em;
    margin-bottom: 2rem;
}

.card {
    background: linear-gradient(145deg, #111827, #1a2235);
    border: 1px solid #1e2d45;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}

.result-card {
    background: linear-gradient(145deg, #0d1f35, #0a1628);
    border: 1px solid #00d4ff44;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1.5rem 0;
    box-shadow: 0 0 40px #00d4ff15;
}

.disease-name {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #00d4ff;
    margin: 0.5rem 0;
}

.confidence-val {
    font-size: 3rem;
    font-weight: 800;
    font-family: 'Syne', sans-serif;
    color: #7b2fff;
}

.label-normal   { color: #22c55e; }
.label-cataract { color: #f59e0b; }
.label-diabetic { color: #ef4444; }
.label-glaucoma { color: #a78bfa; }

.bar-wrap {
    background: #1a2235;
    border-radius: 8px;
    height: 10px;
    margin: 4px 0 12px 0;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.6s ease;
}

.info-box {
    background: #0d1f1a;
    border-left: 3px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin: 1rem 0;
    font-size: 0.88rem;
    color: #94a3b8;
}

.warn-box {
    background: #1f1a0d;
    border-left: 3px solid #f59e0b;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin: 1rem 0;
    font-size: 0.88rem;
    color: #94a3b8;
}

.stButton > button {
    background: linear-gradient(135deg, #00d4ff, #7b2fff);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    cursor: pointer;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.sidebar-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    color: #00d4ff;
    font-size: 1.1rem;
}

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Load label map ────────────────────────────────────────────────
@st.cache_resource
def load_label_map():
    with open("label_map.json") as f:
        data = json.load(f)
    idx2label = {int(k): v for k, v in data["idx2label"].items()}
    return data["label2idx"], idx2label

# ── Load model ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    # Try keras first, then fall back to pkl weights
    if os.path.exists("eye_disease_model.keras"):
        import tensorflow as tf
        return tf.keras.models.load_model("eye_disease_model.keras"), "keras"
    elif os.path.exists("eye_disease_model.pkl"):
        import pickle, tensorflow as tf
        with open("eye_disease_model.pkl", "rb") as f:
            payload = pickle.load(f)
        # Rebuild model architecture then load weights
        from build_model import build_model  # optional helper
        return payload, "pkl"
    else:
        return None, None

# ── Disease info ──────────────────────────────────────────────────
DISEASE_INFO = {
    "normal": {
        "icon": "✅",
        "color": "#22c55e",
        "bar_color": "#22c55e",
        "description": "No signs of eye disease detected. Maintain regular annual eye exams.",
        "advice": "Continue with routine eye care. Use UV-protective eyewear outdoors."
    },
    "cataract": {
        "icon": "🔶",
        "color": "#f59e0b",
        "bar_color": "#f59e0b",
        "description": "Clouding of the eye's natural lens, causing blurry vision.",
        "advice": "Consult an ophthalmologist. Surgical treatment is highly effective."
    },
    "diabetic_retinopathy": {
        "icon": "🔴",
        "color": "#ef4444",
        "bar_color": "#ef4444",
        "description": "Diabetes-related damage to retinal blood vessels.",
        "advice": "Urgent ophthalmology referral needed. Control blood sugar levels."
    },
    "glaucoma": {
        "icon": "🟣",
        "color": "#a78bfa",
        "bar_color": "#a78bfa",
        "description": "Optic nerve damage, often from elevated intraocular pressure.",
        "advice": "Seek specialist care promptly. Early treatment prevents vision loss."
    }
}

IMG_SIZE = 224


def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(model, arr, idx2label):
    probs = model.predict(arr, verbose=0)[0]
    idx   = int(np.argmax(probs))
    return idx2label[idx], float(probs[idx]), probs


def confidence_bar(label, prob, color):
    pct = prob * 100
    st.markdown(f"""
    <div style='display:flex;justify-content:space-between;font-size:0.82rem;color:#94a3b8;margin-top:6px'>
        <span>{label.replace('_',' ').title()}</span>
        <span style='color:{color};font-weight:600'>{pct:.1f}%</span>
    </div>
    <div class='bar-wrap'>
        <div class='bar-fill' style='width:{pct:.1f}%;background:{color}'></div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='sidebar-title'>👁️ Eye Disease AI</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Model:** EfficientNetB0")
    st.markdown("**Classes:** 4")
    st.markdown("**Input:** 224 × 224 px")
    st.markdown("---")
    st.markdown("**Classes detected:**")
    for cls, info in DISEASE_INFO.items():
        st.markdown(f"{info['icon']} {cls.replace('_',' ').title()}")
    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;color:#475569'>"
        "⚠️ For clinical reference only.<br>Not a substitute for medical diagnosis.</div>",
        unsafe_allow_html=True
    )

# ── Main ──────────────────────────────────────────────────────────
st.markdown("<div class='hero-title'>Eye Disease<br>Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-sub'>AI-powered retinal fundus image analysis</div>", unsafe_allow_html=True)

# Load resources
label2idx, idx2label = load_label_map()
model, model_type    = load_model()

if model is None:
    st.error("❌ Model file not found. Place `eye_disease_model.keras` in the app folder.")
    st.stop()

st.success(f"✅ Model loaded ({model_type})")

# Upload
st.markdown("### 📤 Upload Retinal Image")
uploaded = st.file_uploader(
    "Supported formats: JPG, PNG, BMP",
    type=["jpg","jpeg","png","bmp"],
    label_visibility="collapsed"
)

if uploaded:
    image = Image.open(uploaded)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Uploaded image", use_column_width=True)
    with col2:
        st.markdown(f"**Filename:** {uploaded.name}")
        st.markdown(f"**Size:** {image.size[0]} × {image.size[1]} px")
        st.markdown(f"**Mode:** {image.mode}")

    if st.button("🔍 Analyse Image"):
        with st.spinner("Running inference..."):
            arr             = preprocess(image)
            pred, conf, probs = predict(model, arr, idx2label)

        info = DISEASE_INFO.get(pred, DISEASE_INFO["normal"])

        # Result card
        st.markdown(f"""
        <div class='result-card'>
            <div style='font-size:3rem'>{info['icon']}</div>
            <div style='color:#8892a4;font-size:0.85rem;letter-spacing:0.1em;text-transform:uppercase'>
                Diagnosis
            </div>
            <div class='disease-name' style='color:{info["color"]}'>
                {pred.replace('_',' ').title()}
            </div>
            <div class='confidence-val'>{conf*100:.1f}%</div>
            <div style='color:#8892a4;font-size:0.8rem'>confidence</div>
        </div>
        """, unsafe_allow_html=True)

        # Description
        box_class = "info-box" if pred == "normal" else "warn-box"
        st.markdown(f"""
        <div class='{box_class}'>
            <strong>{pred.replace('_',' ').title()}</strong><br>
            {info['description']}<br><br>
            <strong>Recommendation:</strong> {info['advice']}
        </div>
        """, unsafe_allow_html=True)

        # All class probabilities
        st.markdown("### 📊 Probability Breakdown")
        bar_colors = {
            "normal": "#22c55e",
            "cataract": "#f59e0b",
            "diabetic_retinopathy": "#ef4444",
            "glaucoma": "#a78bfa"
        }
        sorted_idx = np.argsort(probs)[::-1]
        for i in sorted_idx:
            lbl   = idx2label[i]
            color = bar_colors.get(lbl, "#00d4ff")
            confidence_bar(lbl, float(probs[i]), color)

        st.markdown(
            "<div style='font-size:0.75rem;color:#475569;margin-top:1rem'>"
            "⚠️ This tool is for educational and research purposes only. "
            "Always consult a qualified ophthalmologist for medical advice.</div>",
            unsafe_allow_html=True
        )

else:
    st.markdown("""
    <div class='card' style='text-align:center;padding:3rem 2rem'>
        <div style='font-size:3rem;margin-bottom:1rem'>🏥</div>
        <div style='color:#94a3b8;font-size:0.95rem'>
            Upload a retinal fundus image to get started.<br>
            The model will classify it into one of 4 categories.
        </div>
    </div>
    """, unsafe_allow_html=True)
