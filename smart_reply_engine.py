
# ============================================
# GMAIL SMART REPLY SYSTEM
# MAIN SMART REPLY ENGINE
# ============================================

import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: Define paths

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "email_dataset" / "email_pairs.csv"


# STEP 2: Load email dataset

data = pd.read_csv(DATA_FILE)

data = data.dropna(subset=["input", "reply"]).copy()

data["input"] = data["input"].astype(str).str.strip()
data["reply"] = data["reply"].astype(str).str.strip()

data = data[
    (data["input"] != "") &
    (data["reply"] != "")
].reset_index(drop=True)


# STEP 3: Create TF-IDF model

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    stop_words=None
)

tfidf_matrix = vectorizer.fit_transform(data["input"])


print("\n================================")
print("GMAIL SMART REPLY ENGINE")
print("================================")

print("Dataset loaded successfully!")
print("Total email pairs:", len(data))
print("Vocabulary size:", len(vectorizer.vocabulary_))


# STEP 4: Generate suggested replies

def generate_replies(email, top_k=3):

    if not isinstance(email, str):
        raise TypeError("Email must be text.")

    email = email.strip()

    if not email:
        return []

    # Convert incoming email into TF-IDF vector

    email_vector = vectorizer.transform([email])

    if email_vector.nnz == 0:
        return []

    # Calculate cosine similarity

    scores = cosine_similarity(
        email_vector,
        tfidf_matrix
    ).flatten()

    # Sort scores from highest to lowest

    sorted_indices = scores.argsort()[::-1]

    suggestions = []
    seen_replies = set()

    for index in sorted_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        reply = data.iloc[index]["reply"]

        # Avoid duplicate suggestions

        if reply.lower() in seen_replies:
            continue

        seen_replies.add(reply.lower())

        suggestions.append({

            "matched_email": data.iloc[index]["input"],

            "reply": reply,

            "similarity_score": score

        })

        if len(suggestions) >= top_k:
            break

    return suggestions


# STEP 5: Interactive testing
# This section runs only when this file is executed directly.

if __name__ == "__main__":

    print("\nSmart Reply Engine is ready!")

    while True:

        email = input(
            "\nEnter incoming email (or type exit): "
        )

        if email.lower() == "exit":
            print("\nSmart Reply Engine closed.")
            break

        results = generate_replies(email, top_k=3)

        print("\n========== SUGGESTED REPLIES ==========")

        if results:

            for i, result in enumerate(results, start=1):

                print(f"\nSuggestion {i}")

                print("Matched Email:", result["matched_email"])

                print("Suggested Reply:", result["reply"])

                print(
                    "Similarity Score:",
                    round(result["similarity_score"], 4)
                )

        else:
            print("No matching email found.")

        print("\n=======================================")