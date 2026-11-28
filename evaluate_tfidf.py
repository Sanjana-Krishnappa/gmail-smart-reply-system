
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: File paths

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "email_dataset" / "prepared" / "email_train.csv"

TEST_FILE = BASE_DIR / "email_dataset" / "prepared" / "email_test.csv"


# STEP 2: Load datasets

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

print("Training emails:", len(train_data))
print("Testing emails:", len(test_data))


# STEP 3: Create TF-IDF using training data only

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    stop_words=None
)

train_matrix = vectorizer.fit_transform(
    train_data["input"].astype(str)
)


# STEP 4: Test unseen emails

print("\n========== TF-IDF EVALUATION ==========")

for i, row in test_data.iterrows():

    email = str(row["input"])
    expected_reply = str(row["reply"])

    email_vector = vectorizer.transform([email])

    scores = cosine_similarity(
        email_vector,
        train_matrix
    ).flatten()

    top_indices = scores.argsort()[::-1][:3]

    print(f"\nTEST EMAIL {i + 1}")
    print("Incoming Email:", email)

    print("\nExpected Reply:", expected_reply)

    print("\nTop 3 Suggested Replies:")

    for rank, index in enumerate(top_indices, start=1):

        print(f"\nSuggestion {rank}")

        print("Reply:", train_data.iloc[index]["reply"])

        print("Similarity:", round(float(scores[index]), 4))

print("\n========== EVALUATION COMPLETED ==========")
