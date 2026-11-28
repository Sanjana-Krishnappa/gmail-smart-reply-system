import pandas as pd
import numpy as np
import pickle
import json

from pathlib import Path
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------
# STEP 1: Set project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "preprocessing" / "cleaned_train_pairs.csv"
VALIDATION_PATH = BASE_DIR / "preprocessing" / "cleaned_validation_pairs.csv"
TEST_PATH = BASE_DIR / "preprocessing" / "cleaned_test_pairs.csv"

ARTIFACT_DIR = BASE_DIR / "lstm_artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

# --------------------------------
# STEP 2: Load datasets
# --------------------------------

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Datasets loaded successfully!")

# --------------------------------
# STEP 3: Check and clean datasets
# --------------------------------

required_columns = ["input", "reply"]

for df in [train_df, validation_df, test_df]:
    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df.dropna(subset=required_columns, inplace=True)

print("Dataset cleaning completed!")

# --------------------------------
# STEP 4: Create tokenizer
# --------------------------------

tokenizer = Tokenizer(oov_token="<OOV>")

all_texts = (
    train_df["input"].astype(str).tolist()
    + train_df["reply"].astype(str).tolist()
)

tokenizer.fit_on_texts(all_texts)

print("Tokenizer created successfully!")

# --------------------------------
# STEP 5: Calculate MAX_LEN
# --------------------------------

all_sequences = tokenizer.texts_to_sequences(all_texts)

sequence_lengths = [len(sequence) for sequence in all_sequences]

MAX_LEN = int(np.percentile(sequence_lengths, 95))

VOCAB_SIZE = len(tokenizer.word_index) + 1

print("Maximum sequence length:", MAX_LEN)
print("Vocabulary size:", VOCAB_SIZE)

# --------------------------------
# STEP 6: Save tokenizer
# --------------------------------

with open(ARTIFACT_DIR / "tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

# --------------------------------
# STEP 7: Save configuration
# --------------------------------

config = {
    "max_len": int(MAX_LEN),
    "vocab_size": int(VOCAB_SIZE)
}

with open(ARTIFACT_DIR / "config.json", "w") as file:
    json.dump(config, file, indent=4)

print("\nTokenizer and configuration saved successfully!")