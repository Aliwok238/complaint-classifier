from html import escape
from pathlib import Path

import streamlit as st
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DEPARTMENTS = {
    "bank_account": "Bank account",
    "credit_card": "Credit card",
    "credit_reporting": "Credit reporting",
    "debt_collection": "Debt collection",
    "money_transfer": "Money transfer",
    "mortgage": "Mortgage",
    "student_loan": "Student loan",
}

# Made-up complaints for trying the demo in one click
EXAMPLES = {
    "Late fee": (
        "My mortgage company did not apply my payment and charged me a late fee. "
        "I sent the money on time and have the bank statement to prove it."
    ),
    "Blocked transfer": (
        "I sent money to my sister through a payment app. The transfer was "
        "blocked, the money left my balance, and support does not answer."
    ),
    "Unknown debt": (
        "A collection agency keeps calling me about a debt that is not mine. "
        "I asked them to validate the debt in writing and they never did."
    ),
    "Report error": (
        "My credit report shows an account I never opened. I disputed it with "
        "the credit bureau twice, but the wrong information is still there."
    ),
}

# Colors used by style.css
THEMES = {
    "light": {
        "bg": "#f7f8fa",
        "card": "#ffffff",
        "text": "#1a2230",
        "muted": "#5b6675",
        "border": "#d3d9e1",
        "track": "#e6eaef",
        "accent": "#1f4e79",
        "on-accent": "#ffffff",
    },
    "dark": {
        "bg": "#12161c",
        "card": "#1a2029",
        "text": "#e8ecf1",
        "muted": "#9aa6b5",
        "border": "#2d3642",
        "track": "#28313d",
        "accent": "#6ea8dc",
        "on-accent": "#0f1620",
    },
}


# Train once and keep the model in memory
@st.cache_resource(show_spinner="Training the model, please wait...")
def load_model():
    train = load_dataset("liri-uzh/cfpb-complaints-mini")["train"].to_pandas()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000),
    )
    model.fit(train["text"], train["label"])
    return model


def switch_theme():
    is_light = st.session_state.theme == "light"
    st.session_state.theme = "dark" if is_light else "light"


def use_example(example):
    st.session_state.complaint = example
    st.session_state.analyzed = example


def explain(model, features, label, count=6):
    """Return the words and word pairs that pushed the model towards the label."""
    vectorizer, classifier = model[0], model[1]
    weights = classifier.coef_[list(classifier.classes_).index(label)]
    names = vectorizer.get_feature_names_out()

    # Influence = weight of the word in the text * its weight for this label
    influence = features.data * weights[features.indices]
    top = influence.argsort()[::-1][:count]
    return [names[features.indices[i]] for i in top if influence[i] > 0]


def show_result(model, text):
    features = model[0].transform([text])
    if features.nnz == 0:
        st.html(
            '<div class="card">The model does not know any words in this text. '
            "Please enter a complaint in English.</div>"
        )
        return

    # Probability for each of the 7 departments
    probabilities = model[1].predict_proba(features)[0]
    results = sorted(
        zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True
    )
    best_label = results[0][0]

    bars = ""
    for label, probability in results:
        value = "&lt;1%" if probability < 0.005 else f"{probability:.0%}"
        bars += (
            f'<div class="bar-row"><span>{DEPARTMENTS[label]}</span>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width: {probability:.1%}"></div></div>'
            f'<span class="bar-value">{value}</span></div>'
        )

    words = "".join(
        f'<span class="word">{escape(word)}</span>'
        for word in explain(model, features, best_label)
    )

    st.html(
        '<div class="card"><h2>Suggested department</h2>'
        f'<div class="department">{DEPARTMENTS[best_label]}</div></div>'
    )
    st.html(f'<div class="card"><h2>All departments</h2>{bars}</div>')
    st.html(
        '<div class="card"><h2>Words that influenced the answer most</h2>'
        f"{words}</div>"
    )


st.set_page_config(page_title="Complaint Classifier")

# Values that must survive a rerun of the script
st.session_state.setdefault("theme", "light")
st.session_state.setdefault("analyzed", "")

colors = THEMES[st.session_state.theme]
variables = "".join(f"--{name}: {color};" for name, color in colors.items())
st.html(
    f"<style>:root {{color-scheme: {st.session_state.theme}; {variables}}}</style>"
)
st.html(Path(__file__).parent / "style.css")

title_column, theme_column = st.columns([4, 1], vertical_alignment="center")
with title_column:
    st.html(
        '<h1 class="app-title">Complaint Classifier</h1>'
        '<p class="app-subtitle">Finds the right department for a financial '
        "complaint written in English.</p>"
    )
with theme_column:
    next_theme = "Dark" if st.session_state.theme == "light" else "Light"
    st.button(
        f"{next_theme} theme", key="theme_button", on_click=switch_theme, width="stretch"
    )

model = load_model()

st.html('<p class="hint">Try an example or write your own complaint:</p>')
for column, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(name, on_click=use_example, args=(example,), width="stretch")

text = st.text_area("Complaint text", height=180, key="complaint")

if st.button("Classify", key="classify"):
    st.session_state.analyzed = text
    if not text.strip():
        st.html('<div class="card">Please enter a complaint first.</div>')

if st.session_state.analyzed.strip():
    show_result(model, st.session_state.analyzed)

st.html(
    '<div class="card"><h2>About the model</h2>'
    "<p>TF-IDF and logistic regression, trained on 6,469 complaints from the "
    "CFPB database. Accuracy on 1,635 unseen complaints: 85.1%.</p>"
    "<p>It always picks one of 7 departments, even if the text is not a "
    "complaint, and it often confuses bank accounts with money transfers. "
    "A high percentage does not guarantee a correct answer.</p></div>"
)
