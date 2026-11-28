
import pandas as pd
from pathlib import Path

# Main project folder
BASE_DIR = Path(__file__).resolve().parent

# Folder containing the three split files
DATA_FOLDER = BASE_DIR / "email_dataset" / "prepared"

# File paths
train_path = DATA_FOLDER / "email_train.csv"
validation_path = DATA_FOLDER / "email_validation.csv"
test_path = DATA_FOLDER / "email_test.csv"

# Load all three datasets
train_df = pd.read_csv(train_path)
validation_df = pd.read_csv(validation_path)
test_df = pd.read_csv(test_path)

# Display dataset information
print("EMAIL DATASET SPLIT CHECK")
print("-------------------------")

print("\nTraining dataset:")
print("Total examples:", len(train_df))

print("\nValidation dataset:")
print("Total examples:", len(validation_df))

print("\nTesting dataset:")
print("Total examples:", len(test_df))

# Check columns
print("\nColumn names:")
print("Training:", train_df.columns.tolist())
print("Validation:", validation_df.columns.tolist())
print("Testing:", test_df.columns.tolist())

# Check missing values
print("\nMissing values:")
print("Training:\n", train_df.isnull().sum())
print("Validation:\n", validation_df.isnull().sum())
print("Testing:\n", test_df.isnull().sum())

# Check duplicate pairs within each dataset
print("\nDuplicate pairs:")
print("Training:", train_df.duplicated(subset=["input", "reply"]).sum())
print("Validation:", validation_df.duplicated(subset=["input", "reply"]).sum())
print("Testing:", test_df.duplicated(subset=["input", "reply"]).sum())

# Check total examples
total = len(train_df) + len(validation_df) + len(test_df)

print("\nTotal examples across all files:", total)

if total == 302:
    print("\nEMAIL DATASET SPLIT CHECK SUCCESSFUL!")
else:
    print("\nPlease check the dataset split counts.")
