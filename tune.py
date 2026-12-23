from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

train = load_dataset("liri-uzh/cfpb-complaints-mini")["train"].to_pandas()

model = Pipeline([
    ("tfidf", TfidfVectorizer(min_df=2)),
    ("clf", LogisticRegression(max_iter=2000)),
])

# Settings to try: 2 * 2 * 2 * 5 = 40 combinations
params = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__stop_words": [None, "english"],
    "tfidf__sublinear_tf": [False, True],
    "clf__C": [1, 3, 10, 30, 100],
}

search = GridSearchCV(model, params, cv=5, scoring="f1_macro", n_jobs=-1, verbose=1)
search.fit(train["text"], train["label"])

print("Best score:", round(search.best_score_, 3))
print("Best settings:", search.best_params_)