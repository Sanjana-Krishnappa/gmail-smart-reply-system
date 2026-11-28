
import pandas as pd
from pathlib import Path

folder = Path(__file__).parent / "preprocessing"

for split in ["train", "validation", "test"]:

    print("\n==========================")
    print("ANALYSIS:", split)
    print("==========================")

    df = pd.read_csv(
        folder / f"cleaned_{split}_pairs.csv"
    )

    # Number of pairs
    print("Total pairs:", len(df))

    # Average input message length
    input_lengths = df["input"].str.split().str.len()

    print(
        "Average input words:",
        round(input_lengths.mean(), 2)
    )

    # Average reply length
    reply_lengths = df["reply"].str.split().str.len()

    print(
        "Average reply words:",
        round(reply_lengths.mean(), 2)
    )

    # Most frequent replies
    print("\nTop 10 frequent replies:")

    print(
        df["reply"].value_counts().head(10)
    )

    # Show random examples
    print("\nRandom examples:")

    print(
        df[["input", "reply"]].sample(
            min(5, len(df)),
            random_state=42
        )
    )

print("\nDataset analysis completed!")
