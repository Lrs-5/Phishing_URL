from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.features import feature_frame

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "phishing_detector.joblib"

st.set_page_config(page_title="PhishGuard | URL Detection", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
/* Main application background */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #f7f9fc;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
}

/* Fix default text visibility */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp .stMarkdown,
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCaptionContainer"] {
    color: #202124;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #172033;
}

/* Hero section */
.hero {
    padding: 1.5rem 1.8rem;
    border-radius: 18px;
    background: linear-gradient(120deg, #10213b, #174c70);
    color: white;
}

.hero h1 {
    color: white !important;
    margin: 0;
}

.hero p {
    color: #d9e8f5 !important;
    margin: .4rem 0 0;
}

/* Input text */
.stTextInput input {
    color: #202124 !important;
    background-color: white !important;
}

/* Button */
.stButton button {
    color: white !important;
    font-weight: 600;
}

/* Warning and result messages */
[data-testid="stAlert"] p {
    color: inherit;
}

/* Expanders */
[data-testid="stExpander"] {
    color: #202124;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🛡️ PhishGuard</h1><p>Machine Learning-Based Phishing URL Detection · URL-only lexical analysis</p></div>', unsafe_allow_html=True)
st.write("")

if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet. Download the Kaggle dataset, run train.py, then restart this app.")
    st.code("python download_dataset.py\npython train.py\nstreamlit run app.py", language="bash")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
threshold = float(bundle.get("threshold", 0.5))

left, right = st.columns([2, 1])
with left:
    st.subheader("Check a URL")
    url = st.text_input("Enter the website URL", placeholder="https://example.com/login")
    check = st.button("Analyze URL", type="primary", use_container_width=True)
with right:
    st.subheader("Model details")
    st.metric("Selected model", bundle.get("model_name", "Trained classifier"))
    st.caption("Chosen by highest F1-score on the held-out test split.")

if check:
    if not url.strip():
        st.error("Please enter a URL first.")
    else:
        features = feature_frame([url.strip()])
        expected = bundle["feature_columns"]
        features = features.reindex(columns=expected, fill_value=0)
        probability = float(model.predict_proba(features)[0, 1])
        prediction = int(probability >= threshold)
        st.divider()
        if prediction:
            st.error("⚠️ Potential phishing URL detected")
            st.write("Avoid entering passwords, OTPs, payment details, or personal information on this website.")
        else:
            st.success("No strong phishing pattern detected by this model")
            st.write("This result does not prove that the website is safe. Verify the domain before sharing sensitive information.")
        c1, c2 = st.columns(2)
        c1.metric("Estimated phishing score", f"{probability*100:.1f}%")
        c2.metric("Decision threshold", f"{threshold*100:.0f}%")
        with st.expander("URL features extracted"):
            st.dataframe(features.T.rename(columns={0: "Value"}), use_container_width=True)

st.divider()
st.subheader("About this project")
st.write("This application uses measurable lexical and structural characteristics of the URL. It does not open the submitted website, fetch page content, or perform DNS/WHOIS lookups.")
st.caption("Academic demonstration only. A machine-learning prediction can be wrong; do not use it as the sole security control.")

metrics_path = ROOT / "reports" / "model_comparison.csv"
if metrics_path.exists():
    st.subheader("Test-set model comparison")
    metrics = pd.read_csv(metrics_path)
    st.dataframe(metrics.style.format({c: "{:.3f}" for c in metrics.columns if c != "model"}), use_container_width=True, hide_index=True)
    chart_path = ROOT / "reports" / "model_comparison.png"
    if chart_path.exists():
        st.image(str(chart_path), caption="Performance metrics on the held-out test set", use_container_width=True)
