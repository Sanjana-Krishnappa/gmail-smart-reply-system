
from datasets import load_dataset

# Load DailyDialog dataset using Parquet files
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/train-00000-of-00001.parquet",
        "validation": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/validation-00000-of-00001.parquet",
        "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/1354edc25b185125201352b283cf9480c2fa91de/full/test-00000-of-00001.parquet"
    }
)

# Display dataset information
print(dataset)

# Display available dataset portions
print(dataset.keys())

# Display one training example
print(dataset["train"][0])
