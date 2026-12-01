"""
COVID-19 Chest X-Ray Classifier — interactive Streamlit dashboard.

Run from the project root (after training the model with src/train.py):

    streamlit run dashboard/app.py
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import (CLASS_FOLDERS, CLASS_NAMES, CONFUSION_PATH, DATA_DIR, HISTORY_PATH,  # noqa: E402
                    IMG_SIZE, METRICS_PATH, MODEL_PATH, PREDICTIONS_PATH, PROJECT_ROOT)
from data import find_class_root  # noqa: E402
from gradcam import gradcam_heatmap, overlay_heatmap, preprocess  # noqa: E402

# =========================================================
# PAGE SETUP AND STYLE
# =========================================================
st.set_page_config(page_title="COVID-19 X-Ray Classifier", page_icon="🩻",
                   layout="wide", initial_sidebar_state="expanded")

NAVY, CARD, BORDER = "#0B1E2D", "#12293B", "#1F3D52"
ACCENT, TEXT, MUTED, SLATE = "#38BDF8", "#F1F5F9", "#9FB3C8", "#5B7489"
CLASS_COLORS = {"COVID-19": "#F87171", "Normal": "#34D399", "Viral Pneumonia": "#FBBF24"}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label {{
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
h1 a, h2 a, h3 a {{ display: none !important; }}

@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(10px); }}
                     to {{ opacity: 1; transform: translateY(0); }} }}
.hero, .kpi, .panel, .result {{ animation: fadeUp .5s ease both; }}

.hero {{ background: radial-gradient(circle at 88% 15%, rgba(56,189,248,.25), transparent 45%),
                     linear-gradient(135deg, #0F2A40 0%, {CARD} 60%, #0D2233 100%);
         border: 1px solid {BORDER}; border-radius: 24px; padding: 32px 36px; margin-bottom: 24px; }}
.hero .eyebrow {{ color: {ACCENT}; font-size: .74rem; font-weight: 700; letter-spacing: .22em;
                  text-transform: uppercase; margin-bottom: 8px; }}
.hero h1 {{ color: {TEXT}; font-size: 2.3rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -.02em; }}
.hero p {{ color: {MUTED}; font-size: 1.02rem; margin: 0 0 16px 0; }}
.chip {{ display: inline-block; padding: 6px 14px; margin: 0 8px 6px 0; border-radius: 999px;
         font-size: .8rem; font-weight: 600; color: {TEXT}; background: rgba(255,255,255,.06);
         border: 1px solid rgba(255,255,255,.1); }}
.chip b {{ color: {ACCENT}; }}

.kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px; padding: 18px 20px;
        transition: transform .25s ease, border-color .25s ease; }}
.kpi:hover {{ transform: translateY(-3px); border-color: {ACCENT}; }}
.kpi .label {{ color: {MUTED}; font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }}
.kpi .value {{ color: {TEXT}; font-size: 2rem; font-weight: 800; margin: 6px 0 2px 0; }}
.kpi .sub {{ color: {MUTED}; font-size: .85rem; }}
.kpi.accent .value {{ color: {ACCENT}; }}

.section-title {{ color: {TEXT}; font-size: 1.2rem; font-weight: 700; margin: 24px 0 2px 0; }}
.section-sub {{ color: {MUTED}; font-size: .9rem; margin-bottom: 12px; }}
.panel {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px; padding: 18px 22px; }}
.panel h4 {{ color: {ACCENT}; font-size: .76rem; font-weight: 700; letter-spacing: .14em;
             text-transform: uppercase; margin: 0 0 10px 0; }}
.panel ul {{ margin: 0; padding-left: 1.1rem; color: {TEXT}; }}
.panel li {{ margin-bottom: 7px; line-height: 1.5; }}
.panel li b {{ color: {ACCENT}; }}

.result {{ background: linear-gradient(145deg, #13324A, {CARD}); border-radius: 22px; padding: 22px 24px;
           border: 1px solid var(--c); box-shadow: 0 0 0 4px rgba(56,189,248,.06); }}
.result .label {{ color: {MUTED}; font-size: .72rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }}
.result .big {{ color: var(--c); font-size: 2.2rem; font-weight: 800; line-height: 1.1; margin: 8px 0 4px 0; }}
.result .conf {{ color: {TEXT}; font-size: 1rem; margin-bottom: 12px; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 700; }}
.badge.ok {{ background: #34D399; color: {NAVY}; }}
.badge.bad {{ background: #F87171; color: {NAVY}; }}
.badge.warn {{ background: #FBBF24; color: {NAVY}; }}
.note {{ color: {MUTED}; font-size: .85rem; margin-top: 12px; line-height: 1.5; }}
.disclaimer {{ background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.35); color: #FDE68A;
               border-radius: 14px; padding: 12px 16px; font-size: .88rem; margin-bottom: 18px; }}

.stTabs [role="tablist"] {{ gap: 6px !important; width: fit-content !important; padding: 6px !important;
    background: {CARD} !important; border: 1px solid {BORDER} !important; border-radius: 16px !important; }}
.stTabs [role="tab"] {{ height: 44px !important; margin: 0 !important; padding: 0 20px !important;
    border: none !important; border-radius: 12px !important; background: transparent !important;
    color: {MUTED} !important; transition: background .25s ease, color .25s ease !important; }}
.stTabs [role="tab"] p {{ color: inherit !important; font-weight: 600 !important; font-size: .95rem !important; }}
.stTabs [role="tab"]:hover {{ color: {TEXT} !important; background: rgba(255,255,255,.06) !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: linear-gradient(135deg, #7DD3FC, {ACCENT}) !important;
    color: {NAVY} !important; box-shadow: 0 6px 18px rgba(56,189,248,.3) !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}

[data-testid="stSidebar"] {{ background: #081723; border-right: 1px solid {BORDER}; }}
[data-testid="stFileUploader"] section {{ background: {CARD}; border: 1.5px dashed {BORDER}; border-radius: 16px; }}
[data-testid="stFileUploader"] section:hover {{ border-color: {ACCENT}; }}
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOADING MODEL AND RESULTS
# =========================================================
@st.cache_resource(show_spinner="Loading the model …")
def load_model():
    """Load the trained Keras model, or return None if it is not available."""
    if not MODEL_PATH.exists():
        return None
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_reports():
    """Load everything written by src/train.py (None for missing files)."""
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    history = pd.read_csv(HISTORY_PATH) if HISTORY_PATH.exists() else None
    confusion = pd.read_csv(CONFUSION_PATH, index_col=0) if CONFUSION_PATH.exists() else None
    preds = pd.read_csv(PREDICTIONS_PATH) if PREDICTIONS_PATH.exists() else None
    if preds is not None:
        preds = preds[preds["path"].apply(lambda p: (PROJECT_ROOT / p).exists())].reset_index(drop=True)
    return metrics, history, confusion, preds


@st.cache_data(show_spinner="Analysing the X-ray …")
def analyse(image_bytes: bytes, _hash: str):
    """Predict class probabilities and the Grad-CAM heatmap for one image."""
    model = load_model()
    image = Image.open(io.BytesIO(image_bytes))
    arr = preprocess(image)
    probs = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    heatmap = gradcam_heatmap(model, arr, int(np.argmax(probs)))
    return probs, heatmap


model = load_model()
metrics, history, confusion, test_preds = load_reports()


# =========================================================
# HELPERS
# =========================================================
def kpi(label, value, sub="", accent=False):
    st.markdown(f'<div class="kpi{" accent" if accent else ""}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def section(title, subtitle=""):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def style(chart, height):
    return (chart.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=BORDER, domainColor=BORDER,
                            tickColor=BORDER, labelFont="Inter", titleFont="Inter", labelFontSize=12)
            .configure_legend(labelColor=TEXT, title=None, orient="top", labelFont="Inter"))


def display(image: Image.Image, size: int = 340) -> Image.Image:
    """Square, display-sized copy of an image."""
    return image.convert("RGB").resize((size, size), Image.BILINEAR)


def probability_chart(probs):
    df = pd.DataFrame({"Class": CLASS_NAMES, "Probability": probs})
    base = alt.Chart(df).encode(
        y=alt.Y("Class:N", sort=CLASS_NAMES, title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", grid=False, labels=False, ticks=False), title=None),
        tooltip=["Class", alt.Tooltip("Probability:Q", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=6, size=24).encode(
        color=alt.Color("Class:N", scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values())),
                        legend=None))
    text = base.mark_text(align="left", dx=6, color=TEXT, fontWeight=700, font="Inter").encode(
        text=alt.Text("Probability:Q", format=".1%"))
    return style(bars + text, 150)


def result_card(probs, true_label=None):
    idx = int(np.argmax(probs))
    name, conf = CLASS_NAMES[idx], float(probs[idx])
    badges = ""
    if true_label is not None:
        badges += ('<span class="badge ok">✓ Correct</span> ' if true_label == name
                   else f'<span class="badge bad">✗ True label: {true_label}</span> ')
    if conf < 0.6:
        badges += '<span class="badge warn">Low confidence</span>'
    st.markdown(f"""
    <div class="result" style="--c:{CLASS_COLORS[name]}">
      <div class="label">Model prediction</div>
      <div class="big">{name}</div>
      <div class="conf">Confidence: <b>{conf:.1%}</b></div>
      {badges}
      <div class="note">Probabilities for all three classes are shown below. A low-confidence
      result means the model is unsure between classes.</div>
    </div>""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("### 🩻 X-Ray Classifier")
    st.caption("CNN trained to recognise COVID-19, normal lungs and viral pneumonia on chest X-rays.")
    st.markdown("---")
    if model is not None and metrics is not None:
        st.markdown(f"**Model status:** ✅ loaded  \n**Test accuracy:** {metrics['accuracy']:.1%}  \n"
                    f"**Trained on:** {metrics['trained_on']}")
    else:
        st.markdown("**Model status:** ⚠️ not trained yet")
        st.code("python src/download_data.py\npython src/train.py", language="bash")
    st.markdown("---")
    st.caption("⚠️ Educational project. Not a medical device and not for diagnosis.")


# =========================================================
# HEADER
# =========================================================
acc_chip = f'<span class="chip">Test accuracy <b>{metrics["accuracy"]:.1%}</b></span>' if metrics else ""
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Deep learning · Medical imaging</div>
  <h1>COVID-19 Chest X-Ray Classifier</h1>
  <p>Upload a chest X-ray and a convolutional neural network estimates whether it shows
     COVID-19, viral pneumonia or a normal lung — and highlights where it looked.</p>
  <span class="chip"><b>3</b> classes</span>
  {acc_chip}
  <span class="chip">Explained with <b>Grad-CAM</b></span>
  <span class="chip">TensorFlow · Keras</span>
</div>
""", unsafe_allow_html=True)

tab_analyse, tab_perf, tab_data = st.tabs(["🔬  Analyse X-Ray", "📊  Model Performance", "🗂️  Data & Model"])

# =========================================================
# TAB 1 — ANALYSE
# =========================================================
with tab_analyse:
    st.markdown('<div class="disclaimer">⚠️ <b>For education only.</b> This model was trained on a small '
                'public dataset and is not a medical device. It must not be used to diagnose anyone.</div>',
                unsafe_allow_html=True)

    if model is None:
        st.warning("The model has not been trained yet. Run `python src/download_data.py` and "
                   "`python src/train.py`, then reload this page.")
    else:
        sources = ["Upload an image"]
        if test_preds is not None and len(test_preds):
            sources.append("Try a test image")
        source = st.radio("Image source", sources, horizontal=True, label_visibility="collapsed")

        image_bytes, true_label = None, None
        if source == "Upload an image":
            file = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
            if file is not None:
                image_bytes = file.getvalue()
        else:
            c1, c2 = st.columns([1, 2])
            wanted = c1.selectbox("True class", ["Any"] + CLASS_NAMES)
            pool = test_preds if wanted == "Any" else test_preds[test_preds["true"] == wanted]
            new_filter = st.session_state.get("pick_filter") != wanted
            if c2.button("🎲 Pick a random test image", use_container_width=True) or new_filter:
                st.session_state.pick = pool.sample(1).index[0] if len(pool) else None
                st.session_state.pick_filter = wanted
            if st.session_state.get("pick") in test_preds.index:
                row = test_preds.loc[st.session_state.pick]
                image_bytes = (PROJECT_ROOT / row["path"]).read_bytes()
                true_label = row["true"]
                st.caption(f"Image from the test set, never seen during training · `{Path(row['path']).name}`")

        if image_bytes:
            image = Image.open(io.BytesIO(image_bytes))
            probs, heatmap = analyse(image_bytes, hashlib.md5(image_bytes).hexdigest())

            col_img, col_cam, col_res = st.columns([1, 1, 1.15], gap="large")
            with col_img:
                section("X-ray", "Resized input image")
                st.image(display(image))
            with col_cam:
                section("Grad-CAM heatmap", "Red areas influenced the prediction most")
                st.image(display(overlay_heatmap(image, heatmap)))
            with col_res:
                result_card(probs, true_label)
                st.altair_chart(probability_chart(probs), use_container_width=True, theme=None)
        else:
            st.info("Upload a chest X-ray to get a prediction." if source == "Upload an image"
                    else "Pick a test image to get a prediction.")

# =========================================================
# TAB 2 — MODEL PERFORMANCE
# =========================================================
with tab_perf:
    if metrics is None:
        st.warning("No results yet. Train the model with `python src/train.py`.")
    else:
        section("Performance on the test set",
                f"{metrics['test_images']} X-rays that the model never saw during training.")
        k1, k2, k3, k4 = st.columns(4)
        covid = metrics["per_class"]["COVID-19"]
        with k1:
            kpi("Accuracy", f"{metrics['accuracy']:.1%}", "Share of correct predictions", accent=True)
        with k2:
            kpi("Macro F1", f"{metrics['macro_f1']:.2f}", "Balance of precision and recall")
        with k3:
            kpi("COVID-19 recall", f"{covid['recall']:.0%}", "COVID-19 cases detected")
        with k4:
            kpi("Epochs", f"{metrics['epochs_trained']}", "Training passes, with early stopping enabled")

        left, right = st.columns([1, 1.2], gap="large")
        with left:
            section("Confusion matrix", "Rows: true class · Columns: predicted class")
            cm_long = (confusion.rename_axis("True").reset_index()
                       .melt(id_vars="True", var_name="Predicted", value_name="Images"))
            base = alt.Chart(cm_long).encode(
                x=alt.X("Predicted:N", sort=CLASS_NAMES, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("True:N", sort=CLASS_NAMES))
            heat = base.mark_rect(cornerRadius=6).encode(
                color=alt.Color("Images:Q", scale=alt.Scale(range=[CARD, ACCENT]), legend=None),
                tooltip=["True", "Predicted", "Images"])
            labels = base.mark_text(fontSize=18, fontWeight=700, font="Inter").encode(
                text="Images:Q",
                color=alt.condition(alt.datum.Images > float(cm_long["Images"].max()) / 2,
                                    alt.value(NAVY), alt.value(TEXT)))
            st.altair_chart(style(heat + labels, 300), use_container_width=True, theme=None)
        with right:
            section("Results per class", "Precision: how often a prediction is right · Recall: how many cases are found")
            per = pd.DataFrame(metrics["per_class"]).T.rename_axis("Class").reset_index()
            st.dataframe(per, hide_index=True, use_container_width=True, column_config={
                "precision": st.column_config.ProgressColumn("Precision", format="%.2f", min_value=0, max_value=1),
                "recall": st.column_config.ProgressColumn("Recall", format="%.2f", min_value=0, max_value=1),
                "f1": st.column_config.ProgressColumn("F1", format="%.2f", min_value=0, max_value=1),
                "support": st.column_config.NumberColumn("Images", format="%d")})
            worst = min(metrics["per_class"], key=lambda c: metrics["per_class"][c]["recall"])
            st.markdown(f"""
            <div class="panel"><h4>How to read this</h4><ul>
              <li>The model detects <b>{covid['recall']:.0%}</b> of COVID-19 cases in the test set.</li>
              <li>The class it misses most often is <b>{worst}</b>
                  (recall {metrics['per_class'][worst]['recall']:.0%}).</li>
              <li>For a screening tool, a <b>missed COVID-19 case</b> is worse than a false alarm,
                  so COVID-19 recall matters most.</li>
            </ul></div>""", unsafe_allow_html=True)

        if history is not None:
            section("Training history", "If training and validation curves stay close, the model is not overfitting badly.")
            long = history.melt(id_vars="epoch", value_vars=["loss", "val_loss", "accuracy", "val_accuracy"])
            long["Metric"] = long["variable"].str.replace("val_", "").str.capitalize()
            long["Set"] = np.where(long["variable"].str.startswith("val_"), "Validation", "Training")
            c1, c2 = st.columns(2, gap="large")
            for col, metric in ((c1, "Loss"), (c2, "Accuracy")):
                chart = alt.Chart(long[long["Metric"] == metric]).mark_line(point=True, strokeWidth=2.5).encode(
                    x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("value:Q", title=metric, scale=alt.Scale(zero=False)),
                    color=alt.Color("Set:N", scale=alt.Scale(domain=["Training", "Validation"],
                                                             range=[ACCENT, "#FBBF24"])),
                    tooltip=["epoch", "Set", alt.Tooltip("value:Q", format=".3f")])
                col.altair_chart(style(chart, 260), use_container_width=True, theme=None)

# =========================================================
# TAB 3 — DATA & MODEL
# =========================================================
with tab_data:
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        section("Dataset", "COVID CXR Image Dataset (Research), Kaggle")
        if metrics is not None:
            split_df = (pd.DataFrame(metrics["splits"]).rename_axis("Class").reset_index()
                        .melt(id_vars="Class", var_name="Set", value_name="Images"))
            chart = alt.Chart(split_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Set:N", sort=["train", "validation", "test"], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Class:N", sort=CLASS_NAMES),
                y=alt.Y("Images:Q", title="Images"),
                color=alt.Color("Class:N", scale=alt.Scale(domain=list(CLASS_COLORS),
                                                           range=list(CLASS_COLORS.values()))),
                tooltip=["Set", "Class", "Images"])
            st.altair_chart(style(chart, 280), use_container_width=True, theme=None)
            st.caption("Stratified split: 70% training, 15% validation, 15% test, with the same class "
                       "proportions in every set.")
    with right:
        section("Model", "Custom convolutional neural network")
        st.markdown(f"""
        <div class="panel"><h4>Architecture</h4><ul>
          <li>Input: {IMG_SIZE} × {IMG_SIZE} RGB image</li>
          <li><b>Data augmentation</b> during training: small rotations, zooms and shifts</li>
          <li><b>4 convolutional blocks</b> (32 → 64 → 128 → 256 filters) with max pooling</li>
          <li><b>Global average pooling</b>, dropout and a dense layer</li>
          <li>Softmax output over 3 classes · about 1.2 million parameters</li>
          <li>Adam optimizer, class weights, <b>early stopping</b> and learning-rate reduction</li>
        </ul></div>""", unsafe_allow_html=True)

    root = find_class_root(DATA_DIR)
    if root is not None:
        section("Example images", "Three random X-rays from each class")
        cols = st.columns(len(CLASS_NAMES), gap="large")
        rng = np.random.default_rng(7)
        for col, folder, name in zip(cols, CLASS_FOLDERS, CLASS_NAMES):
            folder_path = next(p for p in root.iterdir() if p.is_dir() and p.name.lower() == folder)
            files = sorted(p for p in folder_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            col.markdown(f"<b style='color:{CLASS_COLORS[name]}'>{name}</b>", unsafe_allow_html=True)
            for f in rng.choice(files, size=min(3, len(files)), replace=False):
                col.image(display(Image.open(f), 220))

# =========================================================
# FOOTER
# =========================================================
st.markdown(f'<div style="text-align:center;color:{SLATE};font-size:.8rem;margin-top:40px">'
            "COVID-19 Chest X-Ray Classifier · Habib Iben Hassine · Educational project, not for medical use"
            "</div>", unsafe_allow_html=True)
