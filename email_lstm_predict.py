
import numpy as np
import pandas as pd
import pickle
import json

from pathlib import Path
from functools import lru_cache
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "email_lstm_artifacts"
DATA_DIR = BASE_DIR / "email_dataset" / "prepared"


@lru_cache(maxsize=1)
def load_prediction_resources():

    model = load_model(
        ARTIFACT_DIR / "email_lstm_model.keras"
    )

    with open(ARTIFACT_DIR / "email_tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    with open(ARTIFACT_DIR / "email_config.json", "r") as file:
        config = json.load(file)

    max_len = config["max_len"]

    reply_df = pd.read_csv(DATA_DIR / "email_train.csv")

    candidate_replies = (
        reply_df["reply"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if not candidate_replies:
        raise ValueError("No candidate replies found.")

    return model, tokenizer, max_len, candidate_replies


def predict_email_reply(email_message, top_k=3):

    if not isinstance(email_message, str) or not email_message.strip():
        return []

    model, tokenizer, max_len, candidate_replies = (
        load_prediction_resources()
    )

    email_sequence = tokenizer.texts_to_sequences([email_message])

    email_padded = pad_sequences(
        email_sequence,
        maxlen=max_len,
        padding="post",
        truncating="post"
    )

    reply_sequences = tokenizer.texts_to_sequences(candidate_replies)

    reply_padded = pad_sequences(
        reply_sequences,
        maxlen=max_len,
        padding="post",
        truncating="post"
    )

    email_repeated = np.repeat(
        email_padded,
        len(candidate_replies),
        axis=0
    )

    scores = model.predict(
        [email_repeated, reply_padded],
        verbose=0
    ).flatten()

    top_k = max(1, int(top_k))
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "reply": candidate_replies[index],
            "matching_score": float(scores[index])
        })

    return results


if __name__ == "__main__":

    email = input("Enter your email message: ")

    predictions = predict_email_reply(email)

    print("\nSuggested replies:")

    for i, result in enumerate(predictions, start=1):
        print(f"\n{i}. {result['reply']}")
        print(f"Matching score: {result['matching_score']:.4f}")
