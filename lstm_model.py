
# ==========================================
# GMAIL SMART REPLY SYSTEM
# LSTM MODEL
# ==========================================

# STEP 1: Import libraries

import pandas as pd
import numpy as np
import tensorflow as tf

from pathlib import Path

# STEP 2: Define dataset paths

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "preprocessing" / "cleaned_train_pairs.csv"

VALIDATION_FILE = BASE_DIR / "preprocessing" / "cleaned_validation_pairs.csv"

TEST_FILE = BASE_DIR / "preprocessing" / "cleaned_test_pairs.csv"

# STEP 3: Load datasets

train_data = pd.read_csv(TRAIN_FILE)

validation_data = pd.read_csv(VALIDATION_FILE)

test_data = pd.read_csv(TEST_FILE)

# STEP 4: Check required columns

required_columns = {"input", "reply"}

for dataset in [train_data, validation_data, test_data]:

    if not required_columns.issubset(dataset.columns):
        raise ValueError("Dataset must contain input and reply columns.")

# STEP 5: Remove missing records

train_data = train_data.dropna(subset=["input", "reply"]).copy()

validation_data = validation_data.dropna(subset=["input", "reply"]).copy()

test_data = test_data.dropna(subset=["input", "reply"]).copy()

# STEP 6: Display dataset information

print("\nDATASETS LOADED SUCCESSFULLY!")

print("\nTraining records:", len(train_data))

print("Validation records:", len(validation_data))

print("Testing records:", len(test_data))

print("\nTraining dataset sample:")

print(train_data.head())

print("\nTensorFlow version:", tf.__version__)




# ==========================================
# STEP 7: TOKENIZATION
# ==========================================

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Create tokenizer

tokenizer = Tokenizer(
    num_words=None,
    oov_token="<OOV>"
)

# Fit tokenizer using training messages and replies

training_texts = (
    train_data["input"].astype(str).tolist()
    + train_data["reply"].astype(str).tolist()
)

tokenizer.fit_on_texts(training_texts)

# Convert messages and replies into numerical sequences

train_input_sequences = tokenizer.texts_to_sequences(
    train_data["input"].astype(str)
)

train_reply_sequences = tokenizer.texts_to_sequences(
    train_data["reply"].astype(str)
)

# ==========================================
# STEP 8: FIND MAXIMUM SEQUENCE LENGTH
# ==========================================

all_lengths = (
    [len(seq) for seq in train_input_sequences]
    + [len(seq) for seq in train_reply_sequences]
)

# Use the 95th percentile of training sequence lengths

MAX_LEN = max(1, int(np.percentile(all_lengths, 95)))

# Vocabulary size

VOCAB_SIZE = len(tokenizer.word_index) + 1

print("\nTOKENIZATION COMPLETED!")

print("Vocabulary size:", VOCAB_SIZE)

print("Maximum sequence length:", MAX_LEN)

# ==========================================
# STEP 9: PADDING
# ==========================================

# Pad training sequences

X_train_input = pad_sequences(
    train_input_sequences,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_train_reply = pad_sequences(
    train_reply_sequences,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

# Convert validation and testing datasets

def prepare_sequences(dataset):

    input_sequences = tokenizer.texts_to_sequences(
        dataset["input"].astype(str)
    )

    reply_sequences = tokenizer.texts_to_sequences(
        dataset["reply"].astype(str)
    )

    input_padded = pad_sequences(
        input_sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    reply_padded = pad_sequences(
        reply_sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    return input_padded, reply_padded


X_val_input, X_val_reply = prepare_sequences(validation_data)

X_test_input, X_test_reply = prepare_sequences(test_data)


# ==========================================
# STEP 10: DISPLAY RESULTS
# ==========================================

print("\nPADDING COMPLETED!")

print("\nTraining input shape:", X_train_input.shape)

print("Training reply shape:", X_train_reply.shape)

print("Validation input shape:", X_val_input.shape)

print("Testing input shape:", X_test_input.shape)

print("\nOriginal message:")

print(train_data["input"].iloc[0])

print("\nTokenized message:")

print(train_input_sequences[0])

print("\nPadded message:")

print(X_train_input[0])






# ==========================================
# STEP 11: POSITIVE AND NEGATIVE SAMPLES
# ==========================================

# Function to create training samples

def create_ranking_samples(dataset, reply_pool, tokenizer, max_len, seed):

    # Extract original messages and correct replies

    inputs = dataset["input"].astype(str).tolist()

    positive_replies = dataset["reply"].astype(str).tolist()

    # Create a pool of unique replies

    unique_replies = list(set(reply_pool))

    if len(unique_replies) < 2:
        raise ValueError("Not enough unique replies for negative sampling.")

    # Random number generator

    rng = np.random.default_rng(seed)

    # Generate incorrect replies

    negative_replies = rng.choice(
        unique_replies,
        size=len(inputs)
    )

    # Make sure negative replies are not identical to correct replies

    positive_array = np.array(positive_replies)

    while True:

        same = negative_replies == positive_array

        if not same.any():
            break

        negative_replies[same] = rng.choice(
            unique_replies,
            size=same.sum()
        )

    # Combine positive and negative samples

    all_inputs = inputs + inputs

    all_replies = positive_replies + negative_replies.tolist()

    # Assign labels

    labels = np.array(
        [1] * len(inputs) + [0] * len(inputs)
    )

    # Convert messages and replies into sequences

    input_sequences = tokenizer.texts_to_sequences(all_inputs)

    reply_sequences = tokenizer.texts_to_sequences(all_replies)

    # Apply padding

    X_message = pad_sequences(
        input_sequences,
        maxlen=max_len,
        padding="post",
        truncating="post"
    )

    X_reply = pad_sequences(
        reply_sequences,
        maxlen=max_len,
        padding="post",
        truncating="post"
    )

    # Shuffle the samples

    indices = rng.permutation(len(labels))

    X_message = X_message[indices]
    X_reply = X_reply[indices]
    labels = labels[indices]

    return X_message, X_reply, labels


# ==========================================
# STEP 12: CREATE TRAINING SAMPLES
# ==========================================

# Use training replies as the negative reply pool

reply_pool = train_data["reply"].astype(str).tolist()

# Training samples

X_train_message, X_train_reply_pairs, y_train = create_ranking_samples(
    train_data, reply_pool, tokenizer, MAX_LEN, seed=42
)

# Validation samples

X_val_message, X_val_reply_pairs, y_val = create_ranking_samples(
    validation_data, reply_pool, tokenizer, MAX_LEN, seed=43
)

# Testing samples

X_test_message, X_test_reply_pairs, y_test = create_ranking_samples(
    test_data, reply_pool, tokenizer, MAX_LEN, seed=44
)


# ==========================================
# STEP 13: DISPLAY RESULTS
# ==========================================

print("\nPOSITIVE AND NEGATIVE SAMPLES CREATED!")

print("\nTraining samples:", len(y_train))

print("Validation samples:", len(y_val))

print("Testing samples:", len(y_test))

print("\nTraining labels distribution:")

print("Positive samples:", np.sum(y_train == 1))

print("Negative samples:", np.sum(y_train == 0))

print("\nTraining message shape:", X_train_message.shape)

print("Training reply shape:", X_train_reply_pairs.shape)

print("\nSample message and reply pairs:")

for i in range(5):

    print("\nMessage:", tokenizer.sequences_to_texts(
        [X_train_message[i].tolist()]
    )[0])

    print("Reply:", tokenizer.sequences_to_texts(
        [X_train_reply_pairs[i].tolist()]
    )[0])

    print("Label:", y_train[i])






# ==========================================
# STEP 14: BUILD LSTM MODEL
# ==========================================

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    LSTM,
    Dense,
    Concatenate,
    Dropout
)

# STEP 1: Define input layers

message_input = Input(
    shape=(MAX_LEN,),
    name="message_input"
)

reply_input = Input(
    shape=(MAX_LEN,),
    name="reply_input"
)

# STEP 2: Create shared embedding layer

embedding_layer = Embedding(
    input_dim=VOCAB_SIZE,
    output_dim=128,
    mask_zero=True,
    name="embedding_layer"
)

# STEP 3: Create shared LSTM layer

lstm_layer = LSTM(
    64,
    name="lstm_layer"
)

# STEP 4: Process incoming message

message_embedding = embedding_layer(message_input)

message_vector = lstm_layer(message_embedding)

# STEP 5: Process candidate reply

reply_embedding = embedding_layer(reply_input)

reply_vector = lstm_layer(reply_embedding)

# STEP 6: Combine both representations

combined = Concatenate()(
    [message_vector, reply_vector]
)

# STEP 7: Add dense layers

hidden = Dense(
    64,
    activation="relu"
)(combined)

hidden = Dropout(0.3)(hidden)

# STEP 8: Generate relevance score

output = Dense(
    1,
    activation="sigmoid",
    name="relevance_score"
)(hidden)

# STEP 9: Create final model

lstm_model = Model(
    inputs=[message_input, reply_input],
    outputs=output
)

# STEP 10: Compile model

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

# STEP 11: Display model architecture

print("\nLSTM MODEL CREATED SUCCESSFULLY!")

lstm_model.summary()






# ==========================================
# STEP 15: TRAIN THE LSTM MODEL
# ==========================================

import os

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# Create folder to save trained model

ARTIFACT_DIR = BASE_DIR / "lstm_artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "lstm_model.keras"

# Callback 1: Stop training when validation stops improving

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Callback 2: Save the best model

model_checkpoint = ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Callback 3: Reduce learning rate when improvement slows

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=1,
    min_lr=0.00001,
    verbose=1
)

# Start training

print("\nSTARTING LSTM MODEL TRAINING...\n")

history = lstm_model.fit(
    [X_train_message, X_train_reply_pairs],
    y_train,

    validation_data=(
        [X_val_message, X_val_reply_pairs],
        y_val
    ),

    epochs=10,
    batch_size=128,

    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ],

    verbose=1
)

print("\nLSTM TRAINING COMPLETED!")

print("\nBest model saved at:", MODEL_PATH)






# ==========================================
# STEP 16: EVALUATE LSTM MODEL
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load the best saved model

best_model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate using testing dataset

print("\nEVALUATING LSTM MODEL...\n")

test_loss, test_accuracy, test_auc = best_model.evaluate(
    [X_test_message, X_test_reply_pairs],
    y_test,
    verbose=1
)

# Generate predictions

predictions = best_model.predict(
    [X_test_message, X_test_reply_pairs],
    verbose=1
)

# Convert probabilities into binary predictions

predicted_labels = (predictions >= 0.5).astype(int).flatten()

# Calculate evaluation metrics

accuracy = accuracy_score(y_test, predicted_labels)

precision = precision_score(
    y_test, predicted_labels, zero_division=0
)

recall = recall_score(
    y_test, predicted_labels, zero_division=0
)

f1 = f1_score(
    y_test, predicted_labels, zero_division=0
)

auc = roc_auc_score(y_test, predictions.flatten())

# Display results

print("\n========== LSTM EVALUATION RESULTS ==========")

print("Test Loss:", round(float(test_loss), 4))

print("Accuracy:", round(accuracy * 100, 2), "%")

print("Precision:", round(precision, 4))

print("Recall:", round(recall, 4))

print("F1 Score:", round(f1, 4))

print("ROC AUC:", round(auc, 4))

# Confusion matrix

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, predicted_labels))

# Classification report

print("\nClassification Report:")

print(classification_report(
    y_test,
    predicted_labels,
    target_names=["Irrelevant", "Relevant"],
    zero_division=0
))

print("\nMODEL EVALUATION COMPLETED!")

