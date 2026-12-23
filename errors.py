from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

# Use only the training set: the test set stays untouched
train = load_dataset("liri-uzh/cfpb-complaints-mini")["train"].to_pandas()

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=10, max_iter=2000),
)

# Each complaint is predicted by a model that did not see it in training
probabilities = cross_val_predict(
    model, train["text"], train["label"], cv=5, method="predict_proba"
)

# Probability columns follow the sorted order of labels
labels = sorted(train["label"].unique())
train["predicted"] = [labels[i] for i in probabilities.argmax(axis=1)]
train["confidence"] = probabilities.max(axis=1)

errors = train[train["label"] != train["predicted"]]
print(f"Errors: {len(errors)} of {len(train)}")

print("\nMost common mistakes (true label, predicted label):")
print(errors.groupby(["label", "predicted"]).size().nlargest(5))

# Show the most confident mistakes for the hardest pair of categories
pairs = [("money_transfer", "bank_account"), ("bank_account", "money_transfer")]
for true_label, predicted_label in pairs:
    print(f"\n===== {true_label} -> {predicted_label} =====")
    mask = (errors["label"] == true_label) & (errors["predicted"] == predicted_label)
    for _, row in errors[mask].nlargest(3, "confidence").iterrows():
        print(f"\n[{row['confidence']:.0%}] {row['text'][:600]}")
