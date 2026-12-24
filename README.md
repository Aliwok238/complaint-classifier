# Complaint Classifier

A model that reads a financial complaint in English and sorts it into one of seven departments: bank account, credit card, credit reporting, debt collection, money transfer, mortgage or student loan.

**[Try the live demo](https://complaint-classifier-aliwok.streamlit.app/)** (if it is asleep, wake it up and wait a moment)

![Demo: a complaint about a late fee is sent to the mortgage department](demo.png)

## Results

All scores are for the same 1,635 test complaints. Random guessing would give about 14% accuracy.

| Model | Trained on | Accuracy | Macro F1 |
|---|---|---|---|
| TF-IDF + logistic regression, first version | 6,469 | 0.840 | 0.840 |
| **TF-IDF + logistic regression, tuned (used in the demo)** | 6,469 | **0.851** | **0.852** |
| TF-IDF + logistic regression, tuned | 5,822 | 0.848 | 0.849 |
| DistilBERT, fine-tuned for 6 epochs | 5,822 | 0.845 | 0.845 |

DistilBERT needed part of the training data for validation, so the third row trains the simple model on the same 5,822 complaints. On equal data the two are practically tied: the difference is about 5 complaints. The demo uses the simple model because it is lighter, needs no GPU and makes it easy to show which words influenced the answer.

## Data

[liri-uzh/cfpb-complaints-mini](https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini) on Hugging Face: complaints sent to the US Consumer Financial Protection Bureau in 2022-2023. There are 6,469 training and 1,635 test complaints. The seven classes are balanced artificially; in the full database, credit reporting complaints dominate.

## Method

1. **Compare models.** 5-fold cross-validation on the training set, macro F1: linear SVM 0.835, logistic regression 0.827, naive Bayes 0.780. The gap between the first two is smaller than the variation between folds, and logistic regression also gives probabilities.
2. **Tune settings.** A grid search over 40 combinations raised the cross-validation macro F1 from 0.827 to 0.843.
3. **Study the errors.** See below.
4. **Compare with a neural network.** DistilBERT was fine-tuned in Google Colab, with 10% of the training set held out for validation.

Settings were chosen on the training set only. The test set was used to measure the results.

## Where the model fails

In cross-validation the model made 1,012 mistakes on 6,469 complaints. 28% of them are mix-ups between **bank account** and **money transfer**. In the examples I read, the complaint was often about both, while the label allows only one department. DistilBERT makes the same mistakes just as often. This suggests that the categories overlap, but I read only six examples, so it is not proof.

![Confusion matrix of the tuned model on the test set](confusion_matrix.png)

## Limitations

- It works only with English texts about finance.
- It always picks one of the seven departments, even if the text is not a complaint.
- A high probability does not guarantee a correct answer: some mistakes had a confidence of 97-99%.
- The data is balanced, so results on real complaint traffic may differ.

## Run it locally

The project was developed with Python 3.14.

```
git clone https://github.com/Aliwok238/complaint-classifier.git
cd complaint-classifier
pip install -r requirements.txt
streamlit run app.py
```

| File | Purpose |
|---|---|
| `app.py`, `style.css`, `theme.html` | Streamlit demo and its design |
| `explore.py` | First look at the data |
| `train.py` | Trains the final model and evaluates it on the test set |
| `compare.py` | Compares three models with cross-validation |
| `tune.py` | Searches for the best settings |
| `errors.py` | Shows the most common and most confident mistakes |
| `distilbert.ipynb` | DistilBERT experiment, made for Google Colab with a GPU |

## Author

Ali Aghamammadov
