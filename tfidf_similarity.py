
# ============================================
# GMAIL SMART REPLY
# TF-IDF SIMILARITY MODULE
# ACTUAL DAILYDIALOG DATASET
# ============================================

# STEP 1: Import libraries

import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 2: Define dataset paths

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "email_dataset" / "prepared"

TRAIN_FILE = DATASET_DIR / "email_train.csv"


# STEP 3: Load training dataset

data = pd.read_csv(TRAIN_FILE)

# Check required columns

if not {"input", "reply"}.issubset(data.columns):
    raise ValueError("Dataset must contain input and reply columns.")

# Remove missing records

data = data.dropna(subset=["input", "reply"]).copy()

# Store input messages

messages = data["input"].astype(str).reset_index(drop=True)


# STEP 4: Create TF-IDF vectorizer

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words=None
)


# STEP 5: Fit TF-IDF on training messages

tfidf_matrix = vectorizer.fit_transform(messages)


# STEP 6: Display model information

print("TF-IDF MODEL CREATED SUCCESSFULLY")

print("Training messages:", len(messages))

print("Vocabulary size:", len(vectorizer.vocabulary_))

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# STEP 7: Find similar messages

def find_similar_messages(input_message, top_k=5):

    if not isinstance(input_message, str):
        raise TypeError("Input must be a text message.")

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    input_message = input_message.strip()

    if not input_message:
        return []

    # Convert incoming message into TF-IDF vector

    input_vector = vectorizer.transform([input_message])

    # Check whether known vocabulary words exist

    if input_vector.nnz == 0:
        return []

    # Calculate cosine similarity

    scores = cosine_similarity(
        input_vector,
        tfidf_matrix
    ).flatten()

    # Sort in descending order

    sorted_indices = scores.argsort()[::-1]

    results = []

    # Retrieve top similar messages

    for index in sorted_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        results.append({
    "message": messages.iloc[index],
    "reply": data.iloc[index]["reply"],
    "similarity_score": score
})

        if len(results) >= top_k:
            break

    return results


print("\nTF-IDF similarity module is ready!")


# STEP 8: Interactive TF-IDF testing

print("\nGMAIL SMART REPLY - TF-IDF SYSTEM")

while True:

    sample_email = input(
        "\nEnter an email (or type exit): "
    )

    if sample_email.lower() == "exit":
        break

    suggestions = find_similar_messages(
        sample_email,
        top_k=3
    )

    print("\nTOP 3 SUGGESTED REPLIES")

    if suggestions:

        for i, result in enumerate(suggestions, start=1):

            print(f"\nSuggestion {i}")
            print("Reply:", result["reply"])
            print(
                "Similarity:",
                round(result["similarity_score"], 4)
            )

    else:
        print("No similar emails found.")

# Find the 3 most similar emails
suggestions = find_similar_messages(sample_email, top_k=3)

print("\nTOP 3 SUGGESTED REPLIES")

if suggestions:

    for i, result in enumerate(suggestions, start=1):

        print(f"\nSuggestion {i}")
        print("Similar Email:", result["message"])
        print("Suggested Reply:", result["reply"])
        print("Similarity Score:", round(result["similarity_score"], 3))

else:
    print("No similar emails found.")

