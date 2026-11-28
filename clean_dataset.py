
import pandas as pd
import re
from pathlib import Path
import html

# Input and output folders
base_folder = Path(__file__).parent / "preprocessing"

# Text cleaning function
def clean_text(text):

    if not isinstance(text, str):
        return ""

    # Decode HTML characters
    text = html.unescape(text)

    # Convert to lowercase
    text = text.lower()

    # Remove extra spaces and newlines
    text = re.sub(r"\s+", " ", text)

    # Remove spaces at beginning and end
    text = text.strip()

    return text


# Process all three datasets
for split in ["train", "validation", "test"]:

    print("\nCleaning:", split)

    # Read original extracted data
    df = pd.read_csv(
        base_folder / f"{split}_pairs.csv"
    )

    original_count = len(df)

    # Remove rows with missing values
    df = df.dropna(
        subset=["input", "reply"]
    ).copy()

    # Clean input messages
    df["input"] = df["input"].apply(clean_text)

    # Clean replies
    df["reply"] = df["reply"].apply(clean_text)

    # Remove empty rows
    df = df[
        (df["input"] != "") &
        (df["reply"] != "")
    ].copy()

    # Remove exact duplicate pairs
    # Within each split only
    df = df.drop_duplicates(
        subset=["input", "reply"]
    )

    # Reset index
    df = df.reset_index(drop=True)

    # Save cleaned dataset separately
    output_file = base_folder / f"cleaned_{split}_pairs.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print("Original rows:", original_count)
    print("Final rows:", len(df))
    print("Removed rows:", original_count - len(df))
    print("Saved:", output_file)

print("\nAll datasets cleaned successfully!")
