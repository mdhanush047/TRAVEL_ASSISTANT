import pandas as pd

# Read CSV
df = pd.read_csv("travel_places.csv")

# Convert CSV to JSON
df.to_json(
    "travel_data.json",
    orient="records",
    indent=4,
    force_ascii=False
)

print("CSV converted to JSON successfully!")