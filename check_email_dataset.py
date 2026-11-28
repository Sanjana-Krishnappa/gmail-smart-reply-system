
import pandas as pd
from pathlib import Path

# Find the project folder
BASE_DIR = Path(__file__).resolve().parent

# Locate the email dataset
FILE_PATH = BASE_DIR / "email_dataset" / "email_pairs.csv"

# Load the CSV file
df = pd.read_csv(FILE_PATH)

print("EMAIL DATASET CHECK")
print("-------------------")

# Display total number of examples
print("Total email pairs:", len(df))

# Display column names
print("Column names:", df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate examples
print("\nDuplicate pairs:", df.duplicated().sum())

# Display first 10 examples
print("\nFirst 10 email examples:")
print(df.head(10).to_string(index=False))

# Check whether both required columns exist
if "input" in df.columns and "reply" in df.columns:
    print("\nDataset structure is correct!")
else:
    print("\nDataset structure needs correction!")
