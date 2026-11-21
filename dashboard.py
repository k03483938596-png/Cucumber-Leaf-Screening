
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Cucumber Leaf AI Screening",
    page_icon="🌿",
    layout="wide"
)

MODEL_PATH = "Models_FineTune/MobileNetV2_50_FineTune.keras"

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f0fdf4, #ecfeff);
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #14532d, #15803d);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 35px;
    margin-bottom: 8px;
}

.hero p {
    color: #dcfce7;
    font-size: 16px;
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 18px;
    border-left: 7px solid #16a34a;
    box-shadow: 0 5px 18px rgba(0,0,0,0.07);
    margin-top: 15px;
}

.section-title {
    color: #166534;
    font-size: 23px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

.stButton > button {
    background: #15803d;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #166534;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🌿 Cucumber AI")
    st.markdown("---")
    st.markdown("### Project Information")
    st.write("**System:** Leaf Health Screening")
    st.write("**AI Model:** MobileNetV2")
    st.write("**Training Data:** 50 images per class")
    st.write("**Classes:** 2")
    st.markdown("---")
    st.success("AI Model: Fine-Tuned")
    st.caption("Final Year Project")

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🌿 Cucumber Leaf Health Screening</h1>
    <p>AI-Based Detection of Healthy and Visibly Affected Cucumber Leaves</p>
</div>
""", unsafe_allow_html=True)

# ---------------- METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Model", "MobileNetV2")

with col2:
    st.metric("Training Images", "100")

with col3:
    st.metric("Test Accuracy", "96.05%")

st.markdown("---")

# ---------------- IMAGE UPLOAD ----------------
st.markdown(
    '<p class="section-title">📷 Upload Cucumber Leaf Image</p>',
    unsafe_allow_html=True
)

left, right = st.columns([1, 1], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    st.caption("Supported formats: JPG, JPEG, PNG")

    analyze = st.button(
        "🔍 Analyze Leaf Image",
        use_container_width=True
    )

with right:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Uploaded Cucumber Leaf",
            use_container_width=True
        )
    else:
        st.info("Your uploaded leaf image will appear here.")

# ---------------- PREDICTION ----------------
if analyze:
    if uploaded_file is None:
        st.warning("Please upload a leaf image first.")

    else:
        with st.spinner("AI is analyzing the leaf image..."):

            model = load_model()

            image = Image.open(uploaded_file).convert("RGB")
            image = image.resize((224, 224))

            image_array = np.array(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            prediction = float(model.predict(image_array, verbose=0)[0][0])

            if prediction >= 0.5:
                result = "Visibly Affected"
                confidence = prediction * 100
                result_color = "#dc2626"
                result_icon = "⚠️"
            else:
                result = "Healthy"
                confidence = (1 - prediction) * 100
                result_color = "#16a34a"
                result_icon = "✅"

        st.markdown("---")
        st.markdown(
            '<p class="section-title">📊 AI Screening Result</p>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card" style="border-left-color:{result_color};">
            <h2 style="color:{result_color};">
                {result_icon} {result}
            </h2>
            <h3 style="color:#334155;">
                Confidence: {confidence:.2f}%
            </h3>
        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence / 100)

        st.caption(
            "Confidence represents the model's predicted probability "
            "for the selected class. It is not a guarantee of correctness."
        )

        st.info(
            "This system screens cucumber leaves into two categories: "
            "Healthy and Visibly Affected. It does not identify specific diseases."
        )

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center style='color:#64748b;'>"
    "Cucumber Leaf Health Screening System | Final Year Project"
    "</center>",
    unsafe_allow_html=True
)
