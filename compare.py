from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

# Use only the training set: the test set stays untouched
train = load_dataset("liri-uzh/cfpb-complaints-mini")["train"].to_pandas()

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
}

for name, classifier in models.items():
    model = make_pipeline(
        TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2),
        classifier,
    )
    # 5-fold cross-validation
    scores = cross_val_score(
        model, train["text"], train["label"], cv=5, scoring="f1_macro"
    )
    print(f"{name}: {scores.mean():.3f} (+/- {scores.std():.3f})")