from datasets import load_dataset

# Teaching subset of CFPB complaints (2022-2023)
data = load_dataset("liri-uzh/cfpb-complaints-mini")

# Convert to pandas tables
train = data["train"].to_pandas()
test = data["test"].to_pandas()

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print(train["label"].value_counts())

# One example: the complaint text and its category
print(train["label"][0])
print(train["text"][0][:500])