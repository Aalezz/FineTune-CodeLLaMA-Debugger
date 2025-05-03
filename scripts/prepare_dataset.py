import pandas as pd

# Load raw JSON dataset
df = pd.read_json("scripts/bug_fix_dataset.json")

# Format buggy and fixed code with prompt-style
df["input"] = "### Buggy:\n" + df["buggy_code"]
df["target"] = "### Fixed:\n" + df["fixed_code"]

# Keep only necessary columns
formatted_df = df[["input", "target"]]

# Save as CSV
formatted_df.to_csv("scripts/prepared_data.csv", index=False)

print("✅ Formatted dataset saved to scripts/prepared_data.csv")
