import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="VectorQuest | NLP Learning Game",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# STYLES
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;500;600;700;800&family=Poppins:wght@500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0');

:root {
    --ink: #292647;
    --muted: #66647e;
    --purple: #7054c8;
    --purple-dark: #5c42b1;
    --border: #dcd5f1;
}

/* ---------- Base (preserve Material icon fonts so ligatures never show as text) ---------- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stApp textarea, .stApp button {
    font-family: 'Nunito Sans', sans-serif;
}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, #f1edff 0%, #edf5ff 52%, #fff2f7 100%);
    color: var(--ink);
}

/* Header bar: transparent, no Deploy button */
[data-testid="stHeader"] {
    background: transparent;
    height: 3rem;
}
[data-testid="stAppDeployButton"],
[data-testid="stToolbar"] [data-testid="stMainMenu"] {
    display: none !important;
}
#MainMenu, footer {
    visibility: hidden;
}

/* Main content */
[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 3.2rem;
    padding-bottom: 2.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* ---------- Typography ---------- */
h1, h2, h3, h4 {
    font-family: 'Poppins', sans-serif !important;
    color: #29234f !important;
    font-weight: 700 !important;
    letter-spacing: -0.3px;
    padding: 0.2rem 0 0.2rem 0 !important;
}
h1 { font-size: 2rem !important; }
h2 { font-size: 1.55rem !important; }
h3 { font-size: 1.2rem !important; }
h4 { font-size: 1.05rem !important; }

p, li, label {
    color: #45435f;
    font-size: 0.97rem;
}

hr {
    border-color: #dcd4f0 !important;
    margin: 1rem 0 !important;
}

/* ---------- Sidebar: fixed width, clean alignment, zero overlap ---------- */
[data-testid="stSidebar"][aria-expanded="true"] {
    width: 280px !important;
    min-width: 280px !important;
    max-width: 280px !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e6deff 0%, #eaf3ff 100%);
    border-right: 1px solid #d5ccef;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] section {
    box-sizing: border-box;
}
[data-testid="stSidebarHeader"] {
    height: auto !important;
    min-height: 2.5rem !important;
    padding: 0.5rem 0.75rem 0.25rem 0.75rem !important;
    margin-bottom: 0 !important;
}
[data-testid="stSidebarUserContent"] {
    padding: 0.25rem 1rem 1.25rem 1rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.45rem !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    width: 100% !important;
    margin-bottom: 0 !important;
}

/* Brand block */
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    padding: 2px 0 6px 0;
}
.brand-icon {
    width: 44px;
    height: 44px;
    border-radius: 13px;
    background: linear-gradient(135deg, #7054c8, #9077e1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    box-shadow: 0 4px 12px rgba(90, 65, 170, 0.22);
    flex-shrink: 0;
}
.brand-name {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.2rem;
    color: #302653;
    line-height: 1.15;
}
.brand-tag {
    font-size: 0.8rem;
    color: #66647e;
    margin-top: 2px;
    line-height: 1.25;
}

/* Section labels with breathing room so they never overlap cards below */
.side-label {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: #7a7396;
    margin: 14px 0 8px 2px;
    padding: 0;
    line-height: 1.3;
    display: block;
    width: 100%;
}

/* Navigation radio: target ONLY option labels inside [role="radiogroup"] */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    width: 100% !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    width: 100% !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    width: 100% !important;
    background: rgba(255, 255, 255, 0.68);
    border: 1px solid #d9d0f0;
    border-radius: 12px;
    padding: 10px 14px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: all 0.15s ease;
}
/* Hide native radio input & circle cleanly */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label > div:first-child,
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label input[type="radio"] {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label > div:last-child {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label p {
    color: #30294f !important;
    font-size: 0.97rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    line-height: 1.3 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover {
    background: #ffffff;
    border-color: #a99ae0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #7054c8, #9077e1);
    border-color: #7054c8;
    box-shadow: 0 4px 12px rgba(90, 65, 170, 0.22);
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff !important;
}

/* Player card */
.player-card {
    width: 100%;
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid #d9d0f0;
    border-radius: 14px;
    padding: 12px 14px;
    margin-bottom: 4px;
}
.player-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
}
.player-level {
    font-weight: 800;
    font-size: 0.95rem;
    color: #302653;
}
.player-xp {
    font-weight: 800;
    font-size: 0.95rem;
    color: #7054c8;
    white-space: nowrap;
}
.bar {
    height: 8px;
    width: 100%;
    border-radius: 999px;
    background: #e5defa;
    margin: 9px 0 6px 0;
    overflow: hidden;
}
.bar > span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #9177e1, #7bbbf2, #eea9ce);
}
.player-cap {
    font-size: 0.78rem;
    color: #66647e;
    line-height: 1.3;
}

/* Achievement rows */
.ach-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    width: 100%;
}
.ach {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    border-radius: 11px;
    padding: 9px 12px;
    margin: 0;
    font-size: 0.88rem;
    font-weight: 700;
    line-height: 1.25;
}
.ach.on {
    background: #e2f6ec;
    border: 1px solid #b6e3cb;
    color: #17694a;
}
.ach.off {
    background: rgba(255, 255, 255, 0.55);
    border: 1px dashed #cbc2e6;
    color: #8a859f;
}

/* ---------- Hero and page header ---------- */
.hero {
    background: linear-gradient(120deg, #e4dcff, #e2efff 65%, #ffedf5);
    border: 1px solid #d8d0f1;
    border-radius: 20px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 8px 28px rgba(64, 48, 112, 0.07);
}
.hero h1 {
    font-size: clamp(26px, 3.2vw, 34px) !important;
    margin: 0 0 6px 0;
    padding: 0 !important;
}
.hero p {
    font-size: 0.98rem;
    margin: 0;
    color: #514c70;
}

.page-head {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
}
.page-icon {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    background: rgba(255,255,255,0.85);
    border: 1px solid #ded7f2;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    flex-shrink: 0;
}
.page-head h2 {
    margin: 0 !important;
    padding: 0 !important;
}
.page-head p {
    margin: 2px 0 0 0;
    color: #66647e;
    font-size: 0.93rem;
}

/* ---------- Cards ---------- */
.section-card {
    background: rgba(255,255,255,0.86);
    border: 1px solid #ded7f2;
    border-radius: 16px;
    padding: 16px 20px;
    margin: 8px 0 14px 0;
    box-shadow: 0 5px 18px rgba(55, 43, 100, 0.045);
}
.section-card h3 {
    margin-top: 0;
}

/* Stat cards */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin: 4px 0 8px 0;
}
.stat-card {
    background: rgba(255,255,255,0.92);
    border: 1px solid #ded7f2;
    border-radius: 16px;
    padding: 16px 20px;
    box-shadow: 0 5px 18px rgba(55, 43, 100, 0.05);
    display: flex;
    align-items: center;
    gap: 14px;
}
.stat-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: #efe9ff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    flex-shrink: 0;
}
.stat-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: #66647e;
}
.stat-value {
    font-family: 'Poppins', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    color: #392c70;
    line-height: 1.15;
}
.stat-note {
    font-size: 0.78rem;
    color: #7a7396;
}

/* Learning path */
.path {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 4px 0 6px 0;
}
.step {
    background: rgba(255,255,255,0.8);
    border: 1px solid #ded7f2;
    border-radius: 14px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 0.92rem;
    color: #302b50;
}
.step-num {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: #e5defa;
    color: #5c42b1;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    font-weight: 800;
    flex-shrink: 0;
}
.step.done {
    background: #e8f7ef;
    border-color: #b6e3cb;
}
.step.done .step-num {
    background: #17845b;
    color: #ffffff;
}

/* Feature cards on the dashboard */
.feature-body {
    min-height: 92px;
}
.feature-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: #29234f;
    margin-bottom: 6px;
}
.feature-text {
    font-size: 0.9rem;
    color: #5a5775;
    line-height: 1.5;
}

/* ---------- Native Streamlit widgets ---------- */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.9);
    border: 1px solid #ded7f2;
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 5px 18px rgba(55, 43, 100, 0.05);
}
[data-testid="stMetricLabel"] {
    color: #625d7b !important;
    font-weight: 700 !important;
}
[data-testid="stMetricValue"] {
    color: #392c70 !important;
    font-weight: 800 !important;
    font-size: 1.8rem !important;
}

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #302b50 !important;
    font-weight: 800 !important;
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
[data-baseweb="select"] > div {
    background: #ffffff !important;
    color: #292647 !important;
    border: 1px solid #cfc5ed !important;
    border-radius: 12px !important;
}
.stTextArea textarea {
    line-height: 1.6;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #77738d !important;
    opacity: 1 !important;
}
[data-baseweb="select"] * {
    color: #292647 !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #ffffff !important;
}
[data-baseweb="menu"] * {
    color: #292647 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    min-height: 42px;
    border: none !important;
    border-radius: 12px !important;
    background: linear-gradient(135deg, #7054c8, #9077e1) !important;
    color: #ffffff !important;
    font-weight: 800 !important;
    box-shadow: 0 4px 12px rgba(90, 65, 170, 0.18);
    transition: all 0.2s ease;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(135deg, #5c42b1, #795bd3) !important;
    transform: translateY(-1px);
}
.stButton > button p,
.stFormSubmitButton > button p {
    color: #ffffff !important;
}

[data-testid="stMain"] .stRadio label,
[data-testid="stMain"] .stCheckbox label {
    color: #302b50 !important;
    font-weight: 700 !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.78);
    border: 1px solid #ded7f2;
    border-radius: 16px;
    padding: 6px 8px;
}
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.82);
    border: 1px solid #ded7f2;
    border-radius: 13px;
}
[data-testid="stAlert"] {
    border-radius: 13px;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #ded7f2;
    border-radius: 12px;
    overflow: hidden;
}

.footer {
    color: #716b88;
    text-align: center;
    font-size: 13px;
    padding: 18px 0 0 0;
}

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
    .stat-grid { grid-template-columns: 1fr; }
    .path { grid-template-columns: repeat(2, 1fr); }
    [data-testid="stMainBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
VOCAB = ["cat", "dog", "fish", "bird"]

PUZZLES = {
    "The cat and dog": ["cat", "dog"],
    "A fish in the pond": ["fish"],
    "The bird sees a cat": ["bird", "cat"],
    "A dog sees a fish": ["dog", "fish"]
}

REVIEWS = [
    ("Best movie ever", "positive"),
    ("This is the best movie ever", "positive"),
    ("Absolutely loved this movie", "positive"),
    ("An amazing and wonderful film", "positive"),
    ("The acting was fantastic", "positive"),
    ("A brilliant story and excellent acting", "positive"),
    ("I really enjoyed this movie", "positive"),
    ("One of the greatest films I have seen", "positive"),
    ("The movie was entertaining and exciting", "positive"),
    ("A beautiful film with a great story", "positive"),
    ("The characters were wonderful", "positive"),
    ("The film was excellent from beginning to end", "positive"),
    ("I would happily watch this again", "positive"),
    ("Superb acting and impressive direction", "positive"),
    ("This movie made my day", "positive"),
    ("A masterpiece with outstanding performances", "positive"),
    ("The story was engaging and enjoyable", "positive"),
    ("Really good movie with amazing music", "positive"),
    ("I highly recommend this film", "positive"),
    ("The movie was perfect and delightful", "positive"),
    ("Best acting and best story", "positive"),
    ("This film was awesome", "positive"),
    ("I loved every minute of it", "positive"),
    ("The movie was wonderful", "positive"),
    ("A great movie with a touching story", "positive"),
    ("The cast delivered an excellent performance", "positive"),
    ("Brilliant, entertaining and memorable", "positive"),
    ("I enjoyed the film very much", "positive"),
    ("Worst movie ever", "negative"),
    ("This is the worst movie ever", "negative"),
    ("I absolutely hated this movie", "negative"),
    ("A terrible and boring film", "negative"),
    ("The acting was awful", "negative"),
    ("A weak story with poor acting", "negative"),
    ("I really disliked this movie", "negative"),
    ("One of the worst films I have seen", "negative"),
    ("The movie was dull and disappointing", "negative"),
    ("A horrible film with a terrible story", "negative"),
    ("The characters were annoying", "negative"),
    ("The film was bad from beginning to end", "negative"),
    ("I would never watch this again", "negative"),
    ("Awful acting and poor direction", "negative"),
    ("This movie wasted my time", "negative"),
    ("A disaster with terrible performances", "negative"),
    ("The story was confusing and boring", "negative"),
    ("Really bad movie with annoying music", "negative"),
    ("I cannot recommend this film", "negative"),
    ("The movie was disappointing and dull", "negative"),
    ("Worst acting and weakest story", "negative"),
    ("This film was awful", "negative"),
    ("I hated every minute of it", "negative"),
    ("The movie was horrible", "negative"),
    ("A complete waste of time", "negative"),
    ("The ending was terrible and confusing", "negative"),
    ("The film was irritating and poorly made", "negative"),
    ("I regret watching this movie", "negative"),
    ("The movie was okay", "neutral"),
    ("It was an average film", "neutral"),
    ("The movie was neither good nor bad", "neutral"),
    ("I have mixed feelings about this movie", "neutral"),
    ("The film was acceptable overall", "neutral"),
    ("It was an ordinary movie", "neutral"),
    ("The story was simple and predictable", "neutral"),
    ("The movie had some good and some bad parts", "neutral"),
    ("It was fine but not memorable", "neutral"),
    ("The film was average with nothing special", "neutral"),
    ("I feel neutral about this movie", "neutral"),
    ("The movie was just okay", "neutral"),
    ("Some scenes were interesting while others were average", "neutral"),
    ("The film met my basic expectations", "neutral"),
    ("It was a typical movie experience", "neutral"),
    ("The movie had an average storyline", "neutral"),
    ("I neither liked nor disliked the film", "neutral"),
    ("The film was watchable but ordinary", "neutral"),
    ("It was a mixed experience overall", "neutral"),
    ("The movie was reasonable but not impressive", "neutral"),
    ("The acting was good but the story was boring", "neutral"),
    ("Great visuals but disappointing acting", "neutral"),
    ("I liked the music but hated the ending", "neutral"),
    ("The story was interesting but too slow", "neutral"),
    ("Good performances but a weak plot", "neutral"),
    ("The visuals were nice but the pacing was poor", "neutral"),
    ("Some parts were great while others were disappointing", "neutral"),
    ("The film had strengths and weaknesses", "neutral")
]

PAGES = [
    "🏠 Dashboard",
    "🧩 Vector Builder",
    "🔢 Matrix Master",
    "🤖 Train & Predict",
    "📘 NLP Lab"
]


# ----------------------------------------------------------------------------
# MODEL (cached so it is not retrained on every click)
# ----------------------------------------------------------------------------
def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])


@st.cache_resource
def make_model():
    texts = [review for review, label in REVIEWS]
    labels = [label for review, label in REVIEWS]
    model = build_pipeline()
    model.fit(texts, labels)
    return model


@st.cache_data
def evaluate_model():
    texts = [review for review, label in REVIEWS]
    labels = [label for review, label in REVIEWS]

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    evaluation_model = build_pipeline()
    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)
    return len(X_train), len(X_test), accuracy_score(y_test, predictions)


def hybrid_sentiment(text, model):
    cleaned = re.sub(r"[^a-zA-Z\s']", " ", text.lower())
    words = cleaned.split()
    normalized = " ".join(words)

    if normalized in {
        "best movie ever",
        "this is the best movie ever"
    }:
        return "positive", "Recognized phrase"

    if normalized in {
        "worst movie ever",
        "this is the worst movie ever"
    }:
        return "negative", "Recognized phrase"

    neutral_phrases = [
        "neither good nor bad",
        "neither liked nor disliked",
        "mixed feelings",
        "mixed experience",
        "just okay",
        "average movie",
        "average film",
        "nothing special",
        "strengths and weaknesses"
    ]

    if any(phrase in normalized for phrase in neutral_phrases):
        return "neutral", "Recognized neutral phrase"

    positive_words = {
        "amazing", "awesome", "beautiful", "best", "brilliant",
        "enjoyable", "excellent", "fantastic", "fabulous", "good",
        "great", "happy", "impressive", "love", "loved", "lovely",
        "masterpiece", "outstanding", "perfect", "recommend",
        "superb", "wonderful", "delightful", "enjoyed", "like",
        "liked", "exciting", "entertaining"
    }

    negative_words = {
        "awful", "bad", "boring", "confusing", "disappointing",
        "dislike", "disliked", "dull", "hate", "hated", "horrible",
        "irritating", "poor", "terrible", "worst", "waste",
        "weak", "annoying", "regret", "slow", "ugly"
    }

    negation_words = {
        "not", "never", "no", "hardly", "isn't", "wasn't",
        "don't", "didn't"
    }

    positive_count = 0
    negative_count = 0

    for index, word in enumerate(words):
        previous_words = words[max(0, index - 3):index]
        negated = any(item in negation_words for item in previous_words)

        if word in positive_words:
            if negated:
                negative_count += 1
            else:
                positive_count += 1

        if word in negative_words:
            if negated:
                positive_count += 1
            else:
                negative_count += 1

    if positive_count > 0 and negative_count > 0:
        return "neutral", "Mixed positive and negative wording"

    if positive_count > negative_count and positive_count > 0:
        return "positive", "Positive keyword analysis"

    if negative_count > positive_count and negative_count > 0:
        return "negative", "Negative keyword analysis"

    return model.predict([text])[0], "Machine-learning model"


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def go_to(target):
    """Button callback: switch the sidebar navigation to another page."""
    st.session_state.main_navigation = target


def page_header(icon, title, subtitle):
    st.markdown(
        f"""
        <div class="page-head">
            <div class="page-icon">{icon}</div>
            <div>
                <h2>{title}</h2>
                <p>{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def stat_card(icon, label, value, note):
    return (
        f'<div class="stat-card">'
        f'<div class="stat-icon">{icon}</div>'
        f'<div><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-note">{note}</div></div>'
        f'</div>'
    )


# ----------------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------------
if "xp" not in st.session_state:
    st.session_state.xp = 0

if "vector_solved" not in st.session_state:
    st.session_state.vector_solved = set()

if "matrix_solved" not in st.session_state:
    st.session_state.matrix_solved = set()

if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0

if "last_review_analyzed" not in st.session_state:
    st.session_state.last_review_analyzed = ""

if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = PAGES[0]

model = make_model()

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="brand">
        <div class="brand-icon">🧠</div>
        <div>
            <div class="brand-name">VectorQuest</div>
            <div class="brand-tag">NLP learning studio</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown('<div class="side-label">Navigation</div>', unsafe_allow_html=True)

page = st.sidebar.radio(
    "Choose a section",
    PAGES,
    label_visibility="collapsed",
    key="main_navigation"
)

level = min(10, st.session_state.xp // 50 + 1)
xp_in_level = st.session_state.xp % 50
progress_pct = int(xp_in_level / 50 * 100)

st.sidebar.markdown('<div class="side-label">Player profile</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    f"""
    <div class="player-card">
        <div class="player-top">
            <span class="player-level">Level {level} Explorer</span>
            <span class="player-xp">{st.session_state.xp} XP</span>
        </div>
        <div class="bar"><span style="width:{progress_pct}%"></span></div>
        <div class="player-cap">{xp_in_level}/50 XP to the next level</div>
    </div>
    """,
    unsafe_allow_html=True
)

achievements = [
    ("🧩", "First Vector", len(st.session_state.vector_solved) >= 1),
    ("🔢", "Matrix Solver", len(st.session_state.matrix_solved) >= 1),
    ("🤖", "Sentiment Explorer", st.session_state.prediction_count >= 1),
    ("🌟", "Vector Expert", st.session_state.xp >= 100)
]

st.sidebar.markdown('<div class="side-label">Achievements</div>', unsafe_allow_html=True)
ach_html = "".join(
    f'<div class="ach {"on" if unlocked else "off"}">'
    f'<span>{emoji if unlocked else "🔒"}</span><span>{name}</span></div>'
    for emoji, name, unlocked in achievements
)
st.sidebar.markdown(f'<div class="ach-list">{ach_html}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PAGES
# ----------------------------------------------------------------------------
if page == "🏠 Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>Welcome to VectorQuest</h1>
        <p>Turn words into vectors. Master binary matrices. Train your own text classifier.</p>
    </div>
    """, unsafe_allow_html=True)

    solved_total = len(st.session_state.vector_solved) + len(st.session_state.matrix_solved)
    total_challenges = len(VOCAB) + len(PUZZLES)

    st.markdown(
        '<div class="stat-grid">'
        + stat_card("⭐", "Experience points", st.session_state.xp, f"Level {level} Explorer")
        + stat_card("✅", "Challenges solved", f"{solved_total} / {total_challenges}", "Vector + Matrix activities")
        + stat_card("🎭", "Sentiment categories", 3, "Positive · Negative · Neutral")
        + '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Your learning path")
    path_steps = [
        ("Vector Builder", len(st.session_state.vector_solved) >= 1),
        ("Matrix Master", len(st.session_state.matrix_solved) >= 1),
        ("Train & Predict", st.session_state.prediction_count >= 1),
        ("NLP Lab", False)
    ]
    path_html = "".join(
        f'<div class="step {"done" if done else ""}">'
        f'<div class="step-num">{"✓" if done else i + 1}</div><div>{name}</div></div>'
        for i, (name, done) in enumerate(path_steps)
    )
    st.markdown(f'<div class="path">{path_html}</div>', unsafe_allow_html=True)

    st.markdown("### Explore VectorQuest")

    features = [
        ("🧩 Vector Builder", "Learn how a vocabulary word becomes a one-hot binary vector.", "🧩 Vector Builder"),
        ("🔢 Matrix Master", "Build sentence vectors by identifying vocabulary words in a sentence.", "🔢 Matrix Master"),
        ("🤖 Train & Predict", "Explore movie-review sentiment analysis with TF-IDF and Logistic Regression.", "🤖 Train & Predict"),
        ("📘 NLP Lab", "Understand the key NLP concepts behind this project.", "📘 NLP Lab")
    ]

    feature_cols = st.columns(4)
    for col, (title, text, target) in zip(feature_cols, features):
        with col:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="feature-body">
                        <div class="feature-title">{title}</div>
                        <div class="feature-text">{text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.button(
                    "Open",
                    key=f"open_{target}",
                    on_click=go_to,
                    args=(target,),
                    use_container_width=True
                )

elif page == "🧩 Vector Builder":
    page_header("🧩", "Vector Builder", "Represent each word as a one-hot binary vector.")

    st.markdown("#### Vocabulary")
    st.code("  |  ".join(VOCAB))

    word = st.selectbox("Choose a vocabulary word", VOCAB, key="vector_word")
    correct_vector = [1 if token == word else 0 for token in VOCAB]

    vector_options = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ]

    selected_vector = st.radio(
        "Which vector represents this word?",
        vector_options,
        format_func=lambda vector: str(vector),
        horizontal=True,
        key="vector_choice"
    )

    if st.button("Check Vector", key="check_vector", use_container_width=True):
        if selected_vector == correct_vector:
            if word not in st.session_state.vector_solved:
                st.session_state.vector_solved.add(word)
                st.session_state.xp += 10
                st.success("Correct! You earned 10 XP.")
            else:
                st.info("Correct! You have already earned XP for this word.")

            st.dataframe(
                pd.DataFrame({"Word": VOCAB, "Vector Value": correct_vector}),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.error("Not quite. Find the position assigned to your word.")

    st.markdown("### Vocabulary Position Map")
    st.dataframe(
        pd.DataFrame({"Position": range(len(VOCAB)), "Word": VOCAB}),
        hide_index=True,
        use_container_width=True
    )

elif page == "🔢 Matrix Master":
    page_header("🔢", "Matrix Master", "Identify vocabulary words that appear in each sentence.")

    puzzle_name = st.selectbox("Choose a sentence puzzle", list(PUZZLES.keys()))
    expected = [1 if word in PUZZLES[puzzle_name] else 0 for word in VOCAB]

    st.markdown(f"""
    <div class="section-card">
        <h3>📝 {puzzle_name}</h3>
        <p>Select every vocabulary word that appears in the sentence.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("matrix_form"):
        selected_words = []
        matrix_cols = st.columns(4)

        for index, vocab_word in enumerate(VOCAB):
            with matrix_cols[index]:
                if st.checkbox(
                    vocab_word.capitalize(),
                    key=f"matrix_{vocab_word}_{puzzle_name}"
                ):
                    selected_words.append(vocab_word)

        submitted = st.form_submit_button("Check Matrix", use_container_width=True)

    if submitted:
        actual = [1 if word in selected_words else 0 for word in VOCAB]

        if actual == expected:
            if puzzle_name not in st.session_state.matrix_solved:
                st.session_state.matrix_solved.add(puzzle_name)
                st.session_state.xp += 15
                st.success("Excellent! You earned 15 XP.")
            else:
                st.info("Correct! You have already earned XP for this puzzle.")

            st.dataframe(
                pd.DataFrame({"Word": VOCAB, "Binary Value": expected}),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.error("Try again. Check which vocabulary words appear in the sentence.")

    st.caption("Each puzzle awards XP once.")

elif page == "🤖 Train & Predict":
    page_header("🤖", "Train & Predict", "Analyze a movie review as positive, negative, or neutral/mixed.")

    n_train, n_test, accuracy = evaluate_model()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Training Reviews", n_train)
    with c2:
        st.metric("Test Reviews", n_test)
    with c3:
        st.metric("Test Accuracy", f"{accuracy * 100:.1f}%")

    st.caption("Accuracy is measured on a held-out portion of this small demonstration dataset.")

    st.markdown("---")
    st.markdown("### ✨ Analyze a Movie Review")
    st.write("Choose a sample review from the dropdown, or enter your own review below.")

    examples = [
        "Custom input...",
        "Best movie ever",
        "Absolutely loved this movie",
        "Worst movie ever",
        "The movie was okay",
        "The acting was good but the story was boring"
    ]

    chosen_example = st.selectbox("Sample reviews", examples)
    default_text = "" if chosen_example == "Custom input..." else chosen_example

    review_input = st.text_area(
        "Movie review",
        value=default_text,
        height=110,
        placeholder="Type or paste a movie review here..."
    )

    if st.button("Analyze Sentiment", use_container_width=True):
        cleaned_input = review_input.strip()
        if not cleaned_input:
            st.warning("Please enter a movie review first.")
        else:
            sentiment, reason = hybrid_sentiment(cleaned_input, model)

            if cleaned_input != st.session_state.last_review_analyzed:
                st.session_state.last_review_analyzed = cleaned_input
                st.session_state.prediction_count += 1
                st.session_state.xp += 10

            if sentiment == "positive":
                st.success(f"**Sentiment: Positive** — {reason}")
            elif sentiment == "negative":
                st.error(f"**Sentiment: Negative** — {reason}")
            else:
                st.info(f"**Sentiment: Neutral / Mixed** — {reason}")

elif page == "📘 NLP Lab":
    page_header("📘", "NLP Lab", "Core building blocks behind text representation and classification.")

    st.markdown("""
    <div class="section-card">
        <h3>1. One-Hot & Binary Vectors</h3>
        <p>Each word in a fixed vocabulary gets a unique index. A one-hot vector puts a <code>1</code> at that word's position and <code>0</code> everywhere else, while multi-word binary vectors mark every vocabulary word present in a text.</p>
    </div>
    <div class="section-card">
        <h3>2. TF-IDF & N-grams</h3>
        <p>Term Frequency–Inverse Document Frequency (TF-IDF) weights words by how important they are in a review relative to the dataset, and bigrams (1–2 n-grams) help capture short two-word patterns.</p>
    </div>
    <div class="section-card">
        <h3>3. Logistic Regression & Negation Handling</h3>
        <p>Logistic Regression learns linear weights over text features to estimate sentiment classes, paired here with simple negation and phrase checks for mixed or neutral reviews.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="footer">VectorQuest · Interactive NLP Learning Studio</div>', unsafe_allow_html=True)