
import pandas as pd
from pathlib import Path

# Dataset folder
folder = Path(__file__).parent / "preprocessing"

# Check all three dataset files
for split in ["train", "validation", "test"]:

    print("\n-----------------------------")
    print("Checking:", split)
    print("-----------------------------")

    file_path = folder / f"{split}_pairs.csv"

    # Read CSV
    df = pd.read_csv(file_path)

    # Display number of rows
    print("Total pairs:", len(df))

    # Display columns
    print("Columns:", df.columns.tolist())

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Check empty messages
    print("\nEmpty inputs:",
          (df["input"].str.strip() == "").sum())

    # Check empty replies
    print("Empty replies:",
          (df["reply"].str.strip() == "").sum())

    # Check duplicate pairs
    print("Duplicate pairs:",
          df.duplicated(
              subset=["input", "reply"]
          ).sum())

    # Display first five rows
    print("\nSample data:")
    print(df.head())

print("\nDataset verification completed!")
