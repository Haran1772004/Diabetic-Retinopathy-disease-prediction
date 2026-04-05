"""
app.py
======
Federated Learning — Diabetic Retinopathy Diagnosis
Author : Major Project Team

Purpose
-------
A Streamlit web application that serves the globally aggregated FL model.
Features:
  - Doctor login / logout
  - Patient info collection
  - DR grade prediction with confidence % and probability chart
  - Downloadable PDF diagnostic report
"""

import io
import os
import logging
from datetime import datetime

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Auth — hardcoded doctor accounts
# ──────────────────────────────────────────────────────────────
USERS = {
    "doctor1": "smart@123",
    "doctor2": "health@456",
    "admin":   "admin@789",
}

# ──────────────────────────────────────────────────────────────
# DR Grade metadata
# ──────────────────────────────────────────────────────────────
DR_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

DR_DESCRIPTIONS = {
    0: "No signs of diabetic retinopathy detected.",
    1: "Mild non-proliferative retinopathy. Early-stage micro-aneurysms present.",
    2: "Moderate NPDR. More than mere micro-aneurysms but less than severe NPDR.",
    3: "Severe NPDR. Any of the '4-2-1 rule' criteria present; high risk of progression.",
    4: "Proliferative DR. New blood vessel growth detected - urgent treatment may be required.",
}

DR_SEVERITY_COLOR = {
    0: "🟢",
    1: "🟡",
    2: "🟠",
    3: "🔴",
    4: "🔴",
}

IMG_SIZE = 224

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "global_model.h5")


# ──────────────────────────────────────────────────────────────
# Login helpers
# ──────────────────────────────────────────────────────────────

def check_login(username: str, password: str) -> bool:
    return USERS.get(username) == password


def show_login_page() -> None:
    """Render a centered login form. Sets session state on success."""
    st.set_page_config(
        page_title="DR Diagnosis | Login",
        page_icon="🔒",
        layout="centered",
    )

    st.markdown(
        """
        <style>
        .login-box {
            background: #f0f4ff;
            border-radius: 16px;
            padding: 2.5rem 3rem;
            box-shadow: 0 4px 24px rgba(0,0,0,0.10);
            max-width: 420px;
            margin: 4rem auto;
        }
        .login-title {
            text-align: center;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .login-subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown('<div class="login-box">', unsafe_allow_html=True)
        st.markdown('<p class="login-title">👁️ DR Diagnosis</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="login-subtitle">Federated AI — Privacy-Preserving Healthcare<br>'
            'Please log in to continue</p>',
            unsafe_allow_html=True,
        )

        with st.form("login_form"):
            username = st.text_input("👤 Username", placeholder="Enter username")
            password = st.text_input("🔑 Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("🔓 Login", use_container_width=True)

        if submitted:
            if check_login(username, password):
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.rerun()
            else:
                st.error("❌ Invalid username or password. Please try again.")

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.caption(
        "Demo accounts: `doctor1 / smart@123`  |  `doctor2 / health@456`  |  `admin / admin@789`"
    )


# ──────────────────────────────────────────────────────────────
# Model loading (cached)
# ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading federated global model…")
def load_model() -> tf.keras.Model:
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"❌ Model file not found at: `{MODEL_PATH}`\n\n"
            "Please complete federated training first:\n"
            "1. Run `python server.py`\n"
            "2. Run `python client.py --hospital_id 1` (up to 5)\n"
            "3. Wait for all 5 FL rounds to complete."
        )
        st.stop()
    logger.info("Loading global model from %s", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    logger.info("Model loaded successfully.")
    return model


# ──────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────

def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    # Fixed: Removed the / 255.0 to perfectly match the client training data logic
    arr = np.array(img, dtype=np.float32) 
    arr = np.expand_dims(arr, axis=0)
    return arr


# ──────────────────────────────────────────────────────────────
# PDF Report Generation
# ──────────────────────────────────────────────────────────────

def _pdf_safe(text: str) -> str:
    """Replace non-Latin-1 characters so fpdf2 Helvetica font doesn't crash."""
    replacements = {
        "\u2014": "-",   # em dash
        "\u2013": "-",   # en dash
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2026": "...", # ellipsis
        "\u00ae": "(R)", # registered trademark
        "\u00a9": "(C)", # copyright
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def generate_pdf_report(
    patient_name: str,
    patient_id: str,
    age: int,
    gender: str,
    doctor_username: str,
    pil_image: Image.Image,
    predicted_class: int,
    confidence_pct: float,
    prob_list: list,
) -> bytes:
    """Generate a professional PDF diagnostic report and return as bytes."""
    try:
        from fpdf import FPDF
    except ImportError:
        st.error("❌ `fpdf2` not installed. Run: `pip install fpdf2`")
        return b""

    now = datetime.now()
    date_str = now.strftime("%d %B %Y")
    time_str = now.strftime("%H:%M:%S")

    pdf = FPDF()
    pdf.add_page()

    # ── Header bar ──────────────────────────────────────────────
    pdf.set_fill_color(30, 58, 138)   # deep blue
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(10, 7)
    pdf.cell(0, 10, "SMARTHEALTH - Diabetic Retinopathy Diagnostic Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(10, 18)
    pdf.cell(0, 6, "Federated AI | Privacy-Preserving Healthcare System", ln=True)

    pdf.set_text_color(0, 0, 0)
    pdf.set_y(35)

    # ── Patient & Doctor Info ────────────────────────────────────
    pdf.set_fill_color(235, 240, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Patient & Examination Details", ln=True, fill=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 11)
    info_rows = [
        ("Patient Name",     _pdf_safe(patient_name)),
        ("Patient ID",       _pdf_safe(patient_id)),
        ("Age",              f"{age} years"),
        ("Gender",           _pdf_safe(gender)),
        ("Examining Doctor", _pdf_safe(doctor_username)),
        ("Report Date",      _pdf_safe(date_str)),
        ("Report Time",      _pdf_safe(time_str)),
    ]
    for label, value in info_rows:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(55, 7, f"{label}:", border=0)
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 7, str(value), ln=True)
    pdf.ln(4)

    # ── Fundus Image ─────────────────────────────────────────────
    pdf.set_fill_color(235, 240, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Uploaded Fundus Image", ln=True, fill=True)
    pdf.ln(2)

    # Save PIL image to a temp buffer
    img_buffer = io.BytesIO()
    pil_image.convert("RGB").save(img_buffer, format="JPEG")
    img_buffer.seek(0)

    # Save temporarily to disk for FPDF
    tmp_img_path = os.path.join(BASE_DIR, "_tmp_report_img.jpg")
    with open(tmp_img_path, "wb") as f:
        f.write(img_buffer.getvalue())

    img_x = pdf.get_x()
    img_y = pdf.get_y()
    pdf.image(tmp_img_path, x=img_x, y=img_y, w=70, h=70)
    pdf.set_y(img_y + 75)

    try:
        os.remove(tmp_img_path)
    except OSError:
        pass

    # ── Diagnosis Result ─────────────────────────────────────────
    pdf.set_fill_color(235, 240, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Diagnosis Result", ln=True, fill=True)
    pdf.ln(2)

    grade_label = DR_LABELS[predicted_class]

    if predicted_class == 0:
        pdf.set_fill_color(0, 180, 80)
    elif predicted_class == 1:
        pdf.set_fill_color(230, 200, 0)
    elif predicted_class == 2:
        pdf.set_fill_color(255, 140, 0)
    else:
        pdf.set_fill_color(210, 30, 30)

    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        0, 12,
        _pdf_safe(f"  Grade {predicted_class} - {grade_label}   |   Confidence: {confidence_pct:.1f}%"),
        ln=True, fill=True
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    pdf.set_font("Helvetica", "I", 11)
    pdf.multi_cell(0, 7, _pdf_safe(f"Clinical Note: {DR_DESCRIPTIONS[predicted_class]}"))
    pdf.ln(4)

    # ── Probability Table ─────────────────────────────────────────
    pdf.set_fill_color(235, 240, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Class Probability Distribution", ln=True, fill=True)
    pdf.ln(2)

    # Table header
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(20,  8, "Grade",        border=1, fill=True)
    pdf.cell(70,  8, "Label",        border=1, fill=True)
    pdf.cell(50,  8, "Probability",  border=1, fill=True, ln=True)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 11)
    for i, (grade, label) in enumerate(DR_LABELS.items()):
        bg = (240, 248, 255) if i % 2 == 0 else (255, 255, 255)
        pdf.set_fill_color(*bg)
        prob_pct = float(prob_list[grade]) * 100.0
            
        pdf.cell(20,  8, str(grade),          border=1, fill=True)
        pdf.cell(70,  8, label,               border=1, fill=True)
        pdf.cell(50,  8, f"{prob_pct:.2f}%",  border=1, fill=True, ln=True)

    pdf.ln(6)

    # ── FL System Info ────────────────────────────────────────────
    pdf.set_fill_color(235, 240, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Model Information", ln=True, fill=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    model_info = [
        ("Architecture",    "EfficientNetB0"),
        ("FL Framework",    "Flower (flwr 1.5.0)"),
        ("FL Rounds",       "5"),
        ("Training Hospitals", "5 (Virtual Silos)"),
        ("Privacy Mechanism", "Differential Privacy - Gaussian Noise on Weights"),
        ("Dataset",         "APTOS 2019 Blindness Detection"),
    ]
    for label, value in model_info:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(60, 6, f"{label}:", border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, value, ln=True)

    # ── Disclaimer / Footer ───────────────────────────────────────
    pdf.ln(6)
    pdf.set_fill_color(255, 243, 205)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "[!] Disclaimer", ln=True, fill=True)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(
        0, 6,
        "This report is generated by an AI system for academic and demonstration purposes ONLY. "
        "It is NOT a certified medical device and must NOT be used as the sole basis for any "
        "clinical decision, diagnosis, or treatment. Always consult a qualified ophthalmologist "
        "or medical professional before making any health-related decisions."
    )

    pdf.set_y(-15)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 6, _pdf_safe(f"SMARTHEALTH | Generated: {date_str} {time_str} | Page 1"), align="C")

    return bytes(pdf.output())


# ──────────────────────────────────────────────────────────────
# Main Streamlit Application
# ──────────────────────────────────────────────────────────────

def main() -> None:
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False

    if not st.session_state["logged_in"]:
        show_login_page()
        return

    st.set_page_config(
        page_title="DR Diagnosis | Federated AI",
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("👁️ Diabetic Retinopathy Diagnosis")
    st.markdown(
        """
        **Federated AI — Privacy-Preserving Healthcare**

        This system uses a global model trained via **Federated Learning** across 5 virtual
        hospitals. Patient data never leaves the local device. Upload a retinal fundus image
        to receive an instant DR severity prediction.
        """
    )
    st.divider()

    with st.sidebar:
        st.header("ℹ️ System Info")
        st.markdown(
            f"""
            **Logged in as:** `{st.session_state['username']}`
            """
        )
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["username"] = ""
            st.rerun()

        st.divider()
        st.markdown(
            """
            | Parameter | Value |
            |-----------|-------|
            | **Architecture** | EfficientNetB0 |
            | **FL Framework** | Flower (flwr 1.5.0) |
            | **FL Rounds** | 5 |
            | **Hospitals** | 5 (Virtual Silos) |
            | **Privacy** | Differential Privacy |
            | **DP Mechanism** | Gaussian Noise on Weights |
            | **Dataset** | APTOS 2019 |
            | **Classes** | 5 (DR Grade 0–4) |
            """
        )
        st.divider()
        st.markdown("### DR Grade Scale")
        for grade, label in DR_LABELS.items():
            st.markdown(f"{DR_SEVERITY_COLOR[grade]} **Grade {grade}** — {label}")

    model = load_model()

    st.subheader("🧑‍⚕️ Patient Information")
    with st.form("patient_form"):
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        with pcol1:
            patient_name = st.text_input("Full Name", placeholder="e.g. John Smith")
        with pcol2:
            patient_id = st.text_input("Patient ID", placeholder="e.g. P-00123")
        with pcol3:
            age = st.number_input("Age", min_value=1, max_value=120, value=40, step=1)
        with pcol4:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        patient_submitted = st.form_submit_button("✅ Confirm Patient Info", use_container_width=True)

    if patient_submitted:
        if not patient_name.strip() or not patient_id.strip():
            st.warning("⚠️ Please fill in Patient Name and Patient ID.")
        else:
            st.session_state["patient_name"] = patient_name.strip()
            st.session_state["patient_id"]   = patient_id.strip()
            st.session_state["age"]          = int(age)
            st.session_state["gender"]       = gender
            st.success(f"✅ Patient **{patient_name}** (ID: {patient_id}) confirmed.")

    patient_ready = all(
        k in st.session_state for k in ["patient_name", "patient_id", "age", "gender"]
    )
    if not patient_ready:
        st.info("ℹ️ Please fill in patient information above before uploading an image.")

    st.divider()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📤 Upload Fundus Image")
        uploaded_file = st.file_uploader(
            label="Choose a retinal fundus image",
            type=["jpg", "jpeg", "png"],
            help="Upload a high-quality fundus photograph (JPG or PNG). "
                 "The image will be resized to 224×224 pixels before inference.",
            disabled=not patient_ready,
        )
        if uploaded_file is not None:
            st.image(
                uploaded_file,
                caption=f"Uploaded: {uploaded_file.name}",
                use_container_width=True,
            )

    with col2:
        st.subheader("🔬 Prediction Results")

        if not patient_ready:
            st.info("Fill in patient information and upload an image to see the prediction.")
        elif uploaded_file is None:
            st.info("Upload a fundus image on the left to see the prediction.")
        else:
            with st.spinner("Running inference…"):
                try:
                    pil_image   = Image.open(uploaded_file)
                    input_arr   = preprocess_image(pil_image)
                    predictions = model.predict(input_arr, verbose=0)
                    prob_vector = predictions[0]
                    
                    logger.info("Raw Prediction Vector: %s", prob_vector)
                    
                    predicted_class  = int(np.argmax(prob_vector))
                    confidence_pct   = float(prob_vector[predicted_class]) * 100.0

                    logger.info(
                        "Prediction: Class %d | Confidence: %.2f%%",
                        predicted_class, confidence_pct
                    )

                    severity_icon = DR_SEVERITY_COLOR[predicted_class]
                    grade_label   = DR_LABELS[predicted_class]

                    st.markdown("#### Predicted DR Grade")
                    st.metric(
                        label=f"{severity_icon} {grade_label}",
                        value=f"Grade {predicted_class}",
                        delta=f"Confidence: {confidence_pct:.1f}%",
                    )
                    st.markdown("---")
                    st.markdown(f"**Clinical Note:** {DR_DESCRIPTIONS[predicted_class]}")
                    st.markdown("---")

                    st.markdown("#### Class Probability Distribution")
                    import pandas as pd
                    chart_data = pd.DataFrame(
                        {
                            "DR Grade": [f"Grade {i}: {DR_LABELS[i]}" for i in range(5)],
                            "Probability (%)": [float(p) * 100.0 for p in prob_vector],
                        }
                    ).set_index("DR Grade")
                    st.bar_chart(chart_data, use_container_width=True)

                    with st.expander("📊 Full Probability Table"):
                        prob_table = pd.DataFrame(
                            {
                                "Grade": list(DR_LABELS.keys()),
                                "Label": list(DR_LABELS.values()),
                                "Probability (%)": [f"{p * 100:.2f}%" for p in prob_vector],
                            }
                        )
                        st.dataframe(prob_table, use_container_width=True, hide_index=True)

                    st.markdown("---")
                    st.markdown("#### 📄 Download Diagnostic Report")

                    pdf_bytes = generate_pdf_report(
                        patient_name    = st.session_state["patient_name"],
                        patient_id      = st.session_state["patient_id"],
                        age             = st.session_state["age"],
                        gender          = st.session_state["gender"],
                        doctor_username = st.session_state["username"],
                        pil_image       = pil_image,
                        predicted_class = predicted_class,
                        confidence_pct  = confidence_pct,
                        prob_list       = prob_vector.tolist(),
                    )

                    if pdf_bytes:
                        date_tag = datetime.now().strftime("%Y%m%d")
                        pid = st.session_state["patient_id"].replace(" ", "_")
                        filename = f"DR_Report_{pid}_{date_tag}.pdf"

                        st.download_button(
                            label="⬇️ Download PDF Report",
                            data=pdf_bytes,
                            file_name=filename,
                            mime="application/pdf",
                            use_container_width=True,
                        )
                        st.success("✅ Report ready! Click above to download.")

                except Exception as exc:
                    st.error(f"❌ Inference failed: {exc}")
                    logger.exception("Inference error")

    st.divider()
    st.caption(
        "⚠️ **Disclaimer:** This tool is for academic demonstration purposes only. "
        "It is NOT a certified medical device and should not be used for clinical decisions. "
        "Always consult a qualified ophthalmologist."
    )

if __name__ == "__main__":
    main()