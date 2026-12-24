import re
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

HERE = Path(__file__).parent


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


def mark_words(text, phrases):
    """Return the text as HTML with the given words and word pairs marked."""
    # The same rule for words as in TfidfVectorizer
    tokens = list(re.finditer(r"\b\w\w+\b", text))
    marked = [False] * len(tokens)
    joined = [False] * len(tokens)
    for i, token in enumerate(tokens):
        word = token.group().lower()
        if word in phrases:
            marked[i] = True
        if i > 0 and f"{tokens[i - 1].group().lower()} {word}" in phrases:
            marked[i - 1] = marked[i] = joined[i] = True

    html, position = "", 0
    for i, token in enumerate(tokens):
        if not marked[i]:
            continue
        # A word pair gets one mark, including the space inside it
        if not joined[i]:
            html += escape(text[position : token.start()]) + "<mark>"
            position = token.start()
        html += escape(text[position : token.end()])
        position = token.end()
        if i + 1 == len(tokens) or not joined[i + 1]:
            html += "</mark>"
    return html + escape(text[position:])


def rack_html(probabilities=None):
    """Draw one slot per department. The most likely one is highlighted."""
    if probabilities is None:
        title = "Seven departments"
        best_label = None
    else:
        best_label = max(probabilities, key=probabilities.get)
        title = f"Send to <strong>{DEPARTMENTS[best_label]}</strong>"

    slots = ""
    for label, name in DEPARTMENTS.items():
        value, level = "", ""
        if probabilities is not None:
            share = probabilities[label]
            value = "&lt;1%" if share < 0.005 else f"{share:.0%}"
            level = f'<span class="level" style="width: {share:.1%}"></span>'
        chosen = " chosen" if label == best_label else ""
        slots += (
            f'<li class="slot{chosen}"><span>{name}</span>'
            f'<span class="value">{value}</span>{level}</li>'
        )
    return f'<p class="verdict">{title}</p><ul class="rack">{slots}</ul>'


st.set_page_config(page_title="Complaint Classifier", layout="wide")
st.html(HERE / "style.css")
st.html(HERE / "theme.html", unsafe_allow_javascript=True)

# The last analyzed complaint must survive a rerun of the script
st.session_state.setdefault("analyzed", "")

st.html(
    '<h1 class="app-title">Complaint Classifier</h1>'
    '<p class="app-subtitle">Reads a financial complaint in English and sorts it '
    "into one of seven departments.</p>"
)

letter_column, rack_column = st.columns([6, 5], gap="large")

with letter_column:
    text = st.text_area(
        "Complaint text",
        height=230,
        key="complaint",
        placeholder="Describe what happened, or pick an example below.",
    )
    if st.button("Classify", key="classify", width="stretch"):
        st.session_state.analyzed = text
        if not text.strip():
            st.html('<p class="note">Please enter a complaint first.</p>')

    st.html('<p class="hint">Examples</p>')
    for column, (name, example) in zip(st.columns(2) * 2, EXAMPLES.items()):
        column.button(name, on_click=use_example, args=(example,), width="stretch")

with rack_column:
    rack = st.empty()
    rack.html(rack_html())
    status = st.container()

details = st.container()

st.html(
    '<h2 class="section-title">About the model</h2><div class="about">'
    "<p>TF-IDF and logistic regression, trained on 6,469 complaints from the "
    "CFPB database. Accuracy on 1,635 unseen complaints: 85.1%.</p>"
    "<p>It always picks one of the seven departments, even if the text is not a "
    "complaint, and it often confuses bank accounts with money transfers. "
    "A high percentage does not guarantee a correct answer.</p></div>"
)

# Load the model last, so the page is visible while it is training
with status:
    model = load_model()

analyzed = st.session_state.analyzed
if analyzed.strip():
    features = model[0].transform([analyzed])
    if features.nnz == 0:
        status.html(
            '<p class="note">The model does not know any words in this text. '
            "Please enter a complaint in English.</p>"
        )
    else:
        probabilities = dict(zip(model.classes_, model[1].predict_proba(features)[0]))
        rack.html(rack_html(probabilities))
        best_label = max(probabilities, key=probabilities.get)
        phrases = explain(model, features, best_label)
        details.html(
            '<h2 class="section-title">What the model noticed</h2>'
            '<p class="hint">The marked words pushed the answer towards '
            f"{DEPARTMENTS[best_label]} the most.</p>"
            f'<div class="letter">{mark_words(analyzed, phrases)}</div>'
        )
