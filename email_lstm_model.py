from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

import pandas as pd
import numpy as np
import json
import pickle

from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Main project folder
BASE_DIR = Path(__file__).resolve().parent

# Email dataset folder
DATA_DIR = BASE_DIR / "email_dataset" / "prepared"

# Folder to save the new email model
ARTIFACT_DIR = BASE_DIR / "email_lstm_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# Load training, validation and testing data
train_df = pd.read_csv(DATA_DIR / "email_train.csv")
validation_df = pd.read_csv(DATA_DIR / "email_validation.csv")
test_df = pd.read_csv(DATA_DIR / "email_test.csv")

print("Email datasets loaded successfully!")

print("Training examples:", len(train_df))
print("Validation examples:", len(validation_df))
print("Testing examples:", len(test_df))

print("\nSample email message:")
print(train_df["input"].iloc[0])

print("\nCorresponding reply:")
print(train_df["reply"].iloc[0])





# --------------------------------
# STEP 2: CREATE EMAIL TOKENIZER
# --------------------------------

# Combine email messages and replies from training data
all_texts = (
    train_df["input"].astype(str).tolist()
    + train_df["reply"].astype(str).tolist()
)

# Create tokenizer
tokenizer = Tokenizer(oov_token="<OOV>")

# Learn the words from training data
tokenizer.fit_on_texts(all_texts)

# Calculate vocabulary size
VOCAB_SIZE = len(tokenizer.word_index) + 1

# Convert text into number sequences
train_input_seq = tokenizer.texts_to_sequences(train_df["input"])
train_reply_seq = tokenizer.texts_to_sequences(train_df["reply"])

validation_input_seq = tokenizer.texts_to_sequences(validation_df["input"])
validation_reply_seq = tokenizer.texts_to_sequences(validation_df["reply"])

test_input_seq = tokenizer.texts_to_sequences(test_df["input"])
test_reply_seq = tokenizer.texts_to_sequences(test_df["reply"])

# Find maximum sequence length across training examples
MAX_LEN = max(
    max(len(seq) for seq in train_input_seq),
    max(len(seq) for seq in train_reply_seq)
)

# Add padding so all sequences have equal length
X_train = pad_sequences(
    train_input_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)
Y_train = pad_sequences(
    train_reply_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)

X_val = pad_sequences(
    validation_input_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)
Y_val = pad_sequences(
    validation_reply_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)

X_test = pad_sequences(
    test_input_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)
Y_test = pad_sequences(
    test_reply_seq, maxlen=MAX_LEN, padding="post", truncating="post"
)

# Save tokenizer
with open(ARTIFACT_DIR / "email_tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

# Save configuration
config = {
    "vocab_size": VOCAB_SIZE,
    "max_len": MAX_LEN
}

with open(ARTIFACT_DIR / "email_config.json", "w") as file:
    json.dump(config, file, indent=4)

print("\nEMAIL TOKENIZER CREATED SUCCESSFULLY!")
print("Vocabulary size:", VOCAB_SIZE)
print("Maximum sequence length:", MAX_LEN)

print("\nTraining input shape:", X_train.shape)
print("Training reply shape:", Y_train.shape)
print("Validation input shape:", X_val.shape)
print("Validation reply shape:", Y_val.shape)
print("Testing input shape:", X_test.shape)
print("Testing reply shape:", Y_test.shape)

print("\nTokenizer and configuration saved successfully!")


# --------------------------------
# STEP 3: BUILD EMAIL LSTM MODEL
# --------------------------------

# Input layer for incoming email
email_input = Input(shape=(MAX_LEN,), name="email_input")

# Input layer for expected reply
reply_input = Input(shape=(MAX_LEN,), name="reply_input")

# Shared embedding layer
embedding = Embedding(
    input_dim=VOCAB_SIZE,
    output_dim=64,
    mask_zero=True
)

email_embedding = embedding(email_input)
reply_embedding = embedding(reply_input)

# Shared LSTM layer
lstm_layer = LSTM(32)

email_vector = lstm_layer(email_embedding)
reply_vector = lstm_layer(reply_embedding)

# Combine both representations
from tensorflow.keras.layers import Concatenate

combined = Concatenate()([email_vector, reply_vector])

# Dense layers
dense = Dense(32, activation="relu")(combined)
dropout = Dropout(0.3)(dense)

# Output layer
output = Dense(1, activation="sigmoid")(dropout)

# Create model
model = Model(
    inputs=[email_input, reply_input],
    outputs=output
)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
print("\nEMAIL LSTM MODEL CREATED SUCCESSFULLY!")
model.summary()

# --------------------------------
# STEP 4: CREATE POSITIVE AND NEGATIVE PAIRS
# --------------------------------

import random

random.seed(42)

def create_training_pairs(email_sequences, reply_sequences, replies):

    positive_emails = email_sequences
    positive_replies = reply_sequences

    negative_replies = []

    for i in range(len(replies)):

        # Find replies that are different from the correct reply
        possible_replies = [
            j for j in range(len(replies))
            if j != i and replies[j] != replies[i]
        ]

        # Select one incorrect reply
        selected_index = random.choice(possible_replies)

        negative_replies.append(reply_sequences[selected_index])

    negative_replies = np.array(negative_replies)

    # Combine correct and incorrect pairs
    email_pairs = np.concatenate(
        [positive_emails, positive_emails]
    )

    reply_pairs = np.concatenate(
        [positive_replies, negative_replies]
    )

    # 1 = correct reply, 0 = incorrect reply
    labels = np.concatenate([
        np.ones(len(positive_emails)),
        np.zeros(len(positive_emails))
    ])

    # Shuffle the pairs
    indices = np.random.permutation(len(labels))

    email_pairs = email_pairs[indices]
    reply_pairs = reply_pairs[indices]
    labels = labels[indices]

    return email_pairs, reply_pairs, labels


# Create training pairs
X_train_pairs, R_train_pairs, labels_train = create_training_pairs(
    X_train, Y_train, train_df["reply"].astype(str).tolist()
)

# Create validation pairs
X_val_pairs, R_val_pairs, labels_val = create_training_pairs(
    X_val, Y_val, validation_df["reply"].astype(str).tolist()
)

# Create testing pairs
X_test_pairs, R_test_pairs, labels_test = create_training_pairs(
    X_test, Y_test, test_df["reply"].astype(str).tolist()
)


print("\nEMAIL TRAINING PAIRS CREATED SUCCESSFULLY!")

print("Training pairs:", len(labels_train))
print("Validation pairs:", len(labels_val))
print("Testing pairs:", len(labels_test))

print("\nTraining email shape:", X_train_pairs.shape)
print("Training reply shape:", R_train_pairs.shape)
print("Training labels shape:", labels_train.shape)

# --------------------------------
# STEP 5: TRAIN EMAIL LSTM MODEL
# --------------------------------

# Save the best model during training
checkpoint = ModelCheckpoint(
    filepath=str(ARTIFACT_DIR / "email_lstm_model.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Stop training if validation performance stops improving
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

print("\nSTARTING EMAIL LSTM MODEL TRAINING...")

history = model.fit(
    [X_train_pairs, R_train_pairs],
    labels_train,
    validation_data=(
        [X_val_pairs, R_val_pairs],
        labels_val
    ),
    epochs=15,
    batch_size=16,
    callbacks=[checkpoint, early_stopping],
    verbose=1
)

print("\nEMAIL LSTM MODEL TRAINED SUCCESSFULLY!")

print("\nBest model saved in:")
print(ARTIFACT_DIR / "email_lstm_model.keras")

# --------------------------------
# STEP 6: EVALUATE EMAIL LSTM MODEL
# --------------------------------

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("\nSTARTING EMAIL MODEL EVALUATION...")

# Evaluate using testing data
test_loss, test_accuracy = model.evaluate(
    [X_test_pairs, R_test_pairs],
    labels_test,
    verbose=1
)

# Predict correct/incorrect reply scores
predictions = model.predict(
    [X_test_pairs, R_test_pairs]
)

# Convert scores into 0 or 1
predicted_labels = (predictions >= 0.5).astype(int).flatten()

# Calculate evaluation metrics
accuracy = accuracy_score(labels_test, predicted_labels)
precision = precision_score(labels_test, predicted_labels, zero_division=0)
recall = recall_score(labels_test, predicted_labels, zero_division=0)
f1 = f1_score(labels_test, predicted_labels, zero_division=0)

print("\nEMAIL MODEL EVALUATION COMPLETED!")

print("Test Loss:", test_loss)
print("Test Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)