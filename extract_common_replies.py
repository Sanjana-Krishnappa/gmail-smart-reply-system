
import pandas as pd
from pathlib import Path

# Read cleaned training dataset
folder = Path(__file__).parent / "preprocessing"

df = pd.read_csv(
    folder / "cleaned_train_pairs.csv"
)

# Count reply frequency
reply_counts = (
    df["reply"]
    .value_counts()
    .reset_index()
)

reply_counts.columns = [
    "reply",
    "frequency"
]

# Calculate word count
reply_counts["word_count"] = (
    reply_counts["reply"]
    .str.split()
    .str.len()
)

# Select short replies
short_replies = reply_counts[
    (reply_counts["word_count"] >= 2) &
    (reply_counts["word_count"] <= 15)
].copy()

# Get up to 300 candidates
short_replies = short_replies.head(300)

# Create output folder
output_folder = Path(__file__).parent / "common_replies"

output_folder.mkdir(exist_ok=True)

# Save candidates
short_replies.to_csv(
    output_folder / "reply_candidates.csv",
    index=False
)

print("Reply candidates extracted!")
print("Number of candidates:", len(short_replies))

print(short_replies.head(20))
