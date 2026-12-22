import pandas as pd
import glob
import os

# prints the first 50 lines of the first parquet file
# and returns the percentage of missing values of each column over all files.

directory_path = "data/pupil_adhd_data/export/raw"
file_paths = glob.glob(os.path.join(directory_path, "*.parquet"))

# Print first 50 rows and data types of the first file
df = pd.read_parquet(file_paths[0])

print("First 50 rows:")
print(df.head(50).to_string())

print("\nColumns and data types:")
print(df.dtypes)

# Calculate missing values across all files
total_rows = 0
missing_counts = None

for file_path in file_paths:
    df = pd.read_parquet(file_path)

    total_rows += len(df)

    file_missing = df.isna().sum()

    if missing_counts is None:
        missing_counts = file_missing
    else:
        missing_counts = missing_counts.add(
            file_missing, fill_value=0
        )

# Calculate percentages
missing_percentages = (missing_counts / total_rows) * 100

# Combine results
missing_stats = pd.DataFrame({
    "Missing values": missing_counts.astype(int),
    "Total rows": total_rows,
    "Missing [%]": missing_percentages
})

print("\nMissing values across all Parquet files:")
print(missing_stats.to_string())