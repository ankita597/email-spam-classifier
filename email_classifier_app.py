import streamlit as st
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_20newsgroups
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Spam Detector", page_icon="✉️", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Space+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0d0d0d;
    color: #f0ede6;
}
h1 { font-family: 'Syne', sans-serif; font-weight: 800; text-align: center; }

.stTextArea textarea {
    background: #1a1a1a !important;
    color: #f0ede6 !important;
    border: 1px solid #3a3a3a !important;
    border-radius: 10px !important;
    font-size: 1rem !important;
}
.result-box {
    margin-top: 24px;
    padding: 28px;
    border-radius: 14px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: 3px;
}
.spam { background: #ff4d4d22; border: 2px solid #ff4d4d; color: #ff4d4d; }
.ham  { background: #4dff9122; border: 2px solid #4dff91; color: #4dff91; }
.subtitle { text-align:center; color:#888; margin-bottom:32px; font-size:0.95rem; }
</style>
""", unsafe_allow_html=True)


def clean(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


@st.cache_resource(show_spinner="Training model…")
def train():
    spam_cats = ['alt.atheism', 'talk.politics.guns', 'talk.politics.misc']
    ham_cats  = ['sci.med', 'sci.space', 'comp.graphics',
                 'rec.sport.hockey', 'soc.religion.christian']

    all_cats = spam_cats + ham_cats
    news = fetch_20newsgroups(subset='all', categories=all_cats,
                              remove=('headers', 'footers', 'quotes'))
    labels = [0 if news.target_names[t] in spam_cats else 1
              for t in news.target]

    X = pd.Series(news.data).apply(clean)
    y = pd.Series(labels)

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    vec = TfidfVectorizer(max_features=15_000, ngram_range=(1, 2),
                          sublinear_tf=True, min_df=2)
    model = MultinomialNB(alpha=0.1)
    model.fit(vec.fit_transform(X_train), y_train)
    return model, vec


model, vec = train()

st.markdown("# ✉️ Spam Detector")
st.markdown('<p class="subtitle">Paste any email or message below</p>',
            unsafe_allow_html=True)

msg = st.text_area("", height=220, placeholder="Type or paste your message here…",
                   label_visibility="collapsed")

if st.button("Check", use_container_width=True, type="primary"):
    if msg.strip():
        pred = model.predict(vec.transform([clean(msg)]))[0]
        if pred == 0:
            st.markdown('<div class="result-box spam">🚨 SPAM</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-box ham">✅ NOT SPAM</div>',
                        unsafe_allow_html=True)
    else:
        st.warning("Please enter a message first.")
