import streamlit as st
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


# Train once and keep the model in memory
@st.cache_resource
def load_model():
    train = load_dataset("liri-uzh/cfpb-complaints-mini")["train"].to_pandas()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000),
    )
    model.fit(train["text"], train["label"])
    return model


model = load_model()

st.title("Complaint Classifier")
st.write("Paste a financial complaint in English to see where it should go.")

text = st.text_area("Complaint text", height=200)

if st.button("Classify"):
    if not text.strip():
        st.warning("Please enter a complaint first.")
    else:
        # Probability for each of the 7 categories
        probabilities = model.predict_proba([text])[0]
        results = sorted(
            zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True
        )
        best_label, best_probability = results[0]
        st.success(f"Department: {best_label} ({best_probability:.0%})")

        st.subheader("Other options")
        for label, probability in results[1:3]:
            st.write(f"{label}: {probability:.0%}")