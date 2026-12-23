import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.pipeline import make_pipeline

data = load_dataset("liri-uzh/cfpb-complaints-mini")
train = data["train"].to_pandas()
test = data["test"].to_pandas()

# Turn text into numbers, then classify (settings chosen in tune.py)
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=10, max_iter=2000),
)

# Learn from the training set only
model.fit(train["text"], train["label"])

# Predict categories for complaints the model has never seen
predictions = model.predict(test["text"])
print(classification_report(test["label"], predictions, digits=3))

# Show which categories get confused with each other
ConfusionMatrixDisplay.from_predictions(
    test["label"], predictions, xticks_rotation=45
)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)