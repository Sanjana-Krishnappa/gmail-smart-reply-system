
from datasets import load_dataset
import csv
from pathlib import Path

print("Loading DailyDialog dataset...")

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/test-00000-of-00001.parquet"
    }
)

# Create output folder
output_folder = Path(__file__).parent / "preprocessing"
output_folder.mkdir(exist_ok=True)

# Process each dataset portion
for split in ["train", "validation", "test"]:

    print(f"\nProcessing {split} data...")

    pairs = []

    for conversation in dataset[split]["utterances"]:

        # Remove empty messages
        messages = [
            message.strip()
            for message in conversation
            if message and message.strip()
        ]

        # Create message-reply pairs
        for i in range(len(messages) - 1):

            input_message = messages[i]
            reply = messages[i + 1]

            pairs.append({
                "input": input_message,
                "reply": reply
            })

    # Save processed data
    output_file = output_folder / f"{split}_pairs.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["input", "reply"]
        )

        writer.writeheader()
        writer.writerows(pairs)

    print(f"{split} pairs created: {len(pairs)}")
    print(f"Saved to: {output_file}")

print("\nDataset preprocessing completed successfully!")
