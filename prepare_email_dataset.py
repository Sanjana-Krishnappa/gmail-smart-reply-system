
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Main project folder
BASE_DIR = Path(__file__).resolve().parent

# Input dataset
INPUT_PATH = BASE_DIR / "email_dataset" / "email_pairs.csv"

# Output folder
OUTPUT_FOLDER = BASE_DIR / "email_dataset" / "prepared"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load email dataset
df = pd.read_csv(INPUT_PATH)

# Check dataset columns
if not {"input", "reply"}.issubset(df.columns):
    raise ValueError("Dataset must contain input and reply columns.")

# Remove missing and duplicate examples
df = df.dropna(subset=["input", "reply"])
df["input"] = df["input"].astype(str).str.strip()
df["reply"] = df["reply"].astype(str).str.strip()
df = df[(df["input"] != "") & (df["reply"] != "")]
df = df.drop_duplicates(subset=["input", "reply"])

# Shuffle and split: 80% training, 10% validation, 10% testing
train_df, temporary_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

# Save all three datasets
train_df.to_csv(OUTPUT_FOLDER / "email_train.csv", index=False)
validation_df.to_csv(OUTPUT_FOLDER / "email_validation.csv", index=False)
test_df.to_csv(OUTPUT_FOLDER / "email_test.csv", index=False)

# Display results
print("EMAIL DATASET SPLIT SUCCESSFUL!")
print("--------------------------------")
print("Total email pairs:", len(df))
print("Training examples:", len(train_df))
print("Validation examples:", len(validation_df))
print("Testing examples:", len(test_df))

print("\nAll three files saved inside:")
print(OUTPUT_FOLDER)
