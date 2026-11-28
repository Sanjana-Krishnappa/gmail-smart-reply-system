
import pickle
import json
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# --------------------------------
# STEP 1: Set project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "lstm_artifacts"

MODEL_PATH = ARTIFACT_DIR / "lstm_model.keras"
TOKENIZER_PATH = ARTIFACT_DIR / "tokenizer.pkl"
CONFIG_PATH = ARTIFACT_DIR / "config.json"

REPLIES_PATH = BASE_DIR / "common_replies" / "common_replies.csv"


# --------------------------------
# STEP 2: Load trained LSTM model
# --------------------------------

model = load_model(MODEL_PATH, compile=False)

print("LSTM model loaded successfully!")


# --------------------------------
# STEP 3: Load tokenizer
# --------------------------------

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

print("Tokenizer loaded successfully!")


# --------------------------------
# STEP 4: Load configuration
# --------------------------------

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

MAX_LEN = config["max_len"]

print("Configuration loaded successfully!")
print("Maximum sequence length:", MAX_LEN)


# --------------------------------
# STEP 5: Load candidate replies
# --------------------------------

replies_df = pd.read_csv(REPLIES_PATH)

candidate_replies = (
    replies_df["reply"]
    .dropna()
    .astype(str)
    .str.strip()
    .drop_duplicates()
    .tolist()
)

candidate_replies = [
    reply for reply in candidate_replies if reply
]

print("Candidate replies loaded:", len(candidate_replies))


# --------------------------------
# STEP 6: Create ranking function
# --------------------------------

def rank_replies(message, candidate_replies):

    if not candidate_replies:
        print("No candidate replies available!")
        return

    # Convert incoming message into numbers
    message_sequence = tokenizer.texts_to_sequences([message])

    message_padded = pad_sequences(
        message_sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # Convert candidate replies into numbers
    reply_sequences = tokenizer.texts_to_sequences(candidate_replies)

    reply_padded = pad_sequences(
        reply_sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # Repeat message for every candidate reply
    message_batch = np.repeat(
        message_padded,
        len(candidate_replies),
        axis=0
    )

    # Generate relevance scores
    scores = model.predict(
        [message_batch, reply_padded],
        verbose=0
    ).flatten()

    # Sort scores from highest to lowest
    ranked_indices = np.argsort(scores)[::-1]

    # Display top 5 replies
    print("\nIncoming message:")
    print(message)

    print("\nTop 5 Ranked Candidate Replies:\n")

    count = 0

    for index in ranked_indices:

        if count >= 5:
            break

        print(
            "Score:", round(float(scores[index]), 4),
            "| Reply:", candidate_replies[index]
        )

        count += 1

    return ranked_indices, scores


# --------------------------------
# STEP 7: Test the LSTM model
# --------------------------------

incoming_message = "Can you please send me the project report?"

rank_replies(
    incoming_message,
    candidate_replies
)
