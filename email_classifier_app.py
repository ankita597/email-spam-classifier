import streamlit as st
import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from sklearn.datasets import fetch_20newsgroups
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector",
    page_icon="✉️",
    layout="wide",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0d0d0d;
    color: #f0ede6;
}
h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }
code, .mono { font-family: 'Space Mono', monospace; }

/* Cards */
.card {
    background: #1a1a1a;
    border: 1px solid #2e2e2e;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 16px;
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    font-family: 'Space Mono', monospace;
    color: #e8ff4d;
}
.metric-label {
    font-size: 0.8rem;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* Result badge */
.badge-spam {
    display: inline-block;
    background: #ff4d4d22;
    border: 2px solid #ff4d4d;
    color: #ff4d4d;
    padding: 10px 28px;
    border-radius: 40px;
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: 3px;
}
.badge-ham {
    display: inline-block;
    background: #4dff9122;
    border: 2px solid #4dff91;
    color: #4dff91;
    padding: 10px 28px;
    border-radius: 40px;
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: 3px;
}
.confidence-bar-bg {
    background: #2e2e2e;
    border-radius: 6px;
    height: 10px;
    width: 100%;
    margin-top: 8px;
}
.stTextArea textarea {
    background: #1a1a1a !important;
    color: #f0ede6 !important;
    border: 1px solid #3a3a3a !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'<.*?>', "", text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@st.cache_resource(show_spinner="🤖 Training model on sample dataset…")
def train_model(use_uploaded: bool = False, csv_bytes: bytes = None):
    """Train TF-IDF + Multinomial NB on a built-in or uploaded dataset."""

    if use_uploaded and csv_bytes:
        df = pd.read_csv(io.BytesIO(csv_bytes))
        # Expect columns: 'Message' and 'Category' (ham/spam)
        df = df[df['Category'] != '{"mode":"full"']
        df['class'] = df['Category'].map({'ham': 1, 'spam': 0})
        df.dropna(subset=['class'], inplace=True)
        X_raw = df['Message'].astype(str)
        y = df['class'].astype(int)
    else:
        # ── Built-in sample: use 20newsgroups (sci.space vs talk.religion.misc)
        # as a proxy for ham vs spam-like content.
        # Real-world: replace with actual spam dataset.
        cats = ['rec.sport.hockey', 'talk.politics.misc',
                'sci.med', 'comp.graphics',
                'alt.atheism', 'soc.religion.christian']
        spam_cats = ['alt.atheism', 'talk.politics.misc']
        news = fetch_20newsgroups(subset='all', categories=cats,
                                  remove=('headers', 'footers', 'quotes'))
        labels = [0 if news.target_names[t] in spam_cats else 1
                  for t in news.target]
        X_raw = pd.Series(news.data)
        y = pd.Series(labels)

    X_clean = X_raw.apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2))
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "cm":        confusion_matrix(y_test, y_pred).tolist(),
        "n_train":   len(X_train),
        "n_test":    len(X_test),
    }
    return model, vectorizer, metrics


def predict(text: str, model, vectorizer):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]  # [P(spam), P(ham)]
    label = int(model.predict(vec)[0])
    return label, proba


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("# ✉️ Email Spam Detector")
st.markdown("Naive Bayes · TF-IDF · Trained on built-in dataset")
st.divider()

# Sidebar – dataset upload
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    uploaded = st.file_uploader(
        "Upload your own email.csv",
        type=["csv"],
        help="CSV must have columns: Message, Category (ham/spam)"
    )
    retrain = st.button("🔄 Retrain", use_container_width=True)

# Train / load model
csv_bytes = uploaded.read() if uploaded else None
use_uploaded = csv_bytes is not None

if "model" not in st.session_state or retrain:
    with st.spinner("Training…"):
        model, vectorizer, metrics = train_model(use_uploaded, csv_bytes)
    st.session_state.model = model
    st.session_state.vectorizer = vectorizer
    st.session_state.metrics = metrics

model      = st.session_state.model
vectorizer = st.session_state.vectorizer
metrics    = st.session_state.metrics

# ── Two-column layout ─────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.markdown("### 🔍 Classify a Message")
    user_msg = st.text_area(
        "Paste your email text here:",
        height=200,
        placeholder="Type or paste email content…",
    )

    examples = {
        "🎉 Prize spam":  "Congratulations! You've been selected to win a FREE iPhone. Click now to claim your prize!",
        "📋 Work email":  "Hi team, please find the Q3 report attached. Let me know if you have any questions.",
        "💊 Pharma spam": "Buy cheap meds online! No prescription needed. 80% off. Act now before stock runs out!",
        "📅 Meeting ham": "Just a reminder that we have a team standup tomorrow at 10 AM. See you then!",
    }
    st.markdown("**Try an example:**")
    ecols = st.columns(4)
    for i, (label, txt) in enumerate(examples.items()):
        if ecols[i].button(label, use_container_width=True):
            user_msg = txt

    classify_btn = st.button("🚀 Classify", type="primary", use_container_width=True)

    if classify_btn or user_msg:
        if user_msg.strip():
            lbl, proba = predict(user_msg, model, vectorizer)
            spam_prob = proba[0]
            ham_prob  = proba[1]

            st.markdown("---")
            st.markdown("#### Result")

            if lbl == 0:
                st.markdown('<span class="badge-spam">🚨 SPAM</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-ham">✅ HAM</span>', unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:16px">
                <div class="metric-label">Spam probability</div>
                <div class="confidence-bar-bg">
                    <div style="width:{spam_prob*100:.1f}%;background:#ff4d4d;height:10px;border-radius:6px"></div>
                </div>
                <div class="mono" style="color:#ff4d4d;margin-top:4px">{spam_prob*100:.1f}%</div>
            </div>
            <div style="margin-top:12px">
                <div class="metric-label">Ham probability</div>
                <div class="confidence-bar-bg">
                    <div style="width:{ham_prob*100:.1f}%;background:#4dff91;height:10px;border-radius:6px"></div>
                </div>
                <div class="mono" style="color:#4dff91;margin-top:4px">{ham_prob*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text first.")

with col_right:
    st.markdown("### 📊 Model Performance")
    m = metrics

    mc1, mc2 = st.columns(2)
    mc1.markdown(f"""
    <div class="card">
      <div class="metric-label">Accuracy</div>
      <div class="metric-value">{m['accuracy']*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
    mc2.markdown(f"""
    <div class="card">
      <div class="metric-label">F1 Score</div>
      <div class="metric-value">{m['f1']*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)

    mc3, mc4 = st.columns(2)
    mc3.markdown(f"""
    <div class="card">
      <div class="metric-label">Precision</div>
      <div class="metric-value">{m['precision']*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
    mc4.markdown(f"""
    <div class="card">
      <div class="metric-label">Recall</div>
      <div class="metric-value">{m['recall']*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("#### Confusion Matrix")
    cm = m['cm']
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Spam", "Actual Ham"],
        columns=["Pred Spam",  "Pred Ham"],
    )
    st.dataframe(cm_df, use_container_width=True)

    st.markdown(f"""
    <div class="card" style="margin-top:8px">
      <div class="metric-label">Training samples</div>
      <div class="mono" style="font-size:1.3rem;color:#e8ff4d">{m['n_train']:,}</div>
      <div class="metric-label" style="margin-top:8px">Test samples</div>
      <div class="mono" style="font-size:1.3rem;color:#e8ff4d">{m['n_test']:,}</div>
    </div>""", unsafe_allow_html=True)

st.divider()
st.caption("Built with Streamlit · scikit-learn · Naive Bayes + TF-IDF")
