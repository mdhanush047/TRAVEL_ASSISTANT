import json

with open("travel_data.json", "r", encoding="utf-8") as f:
    places = json.load(f)

training_data = []

for place in places:

    name = place.get("Place_Name", "")
    location = place.get("Location", "")
    category = place.get("Category", "")
    description = place.get("Description", "")
    activities = place.get("Activities", "")
    season = place.get("Best_Time_To_Visit", "")

    training_data.append({
        "instruction": f"Suggest a tourist place in {location}.",
        "input": "",
        "output": f"{name} is a {category}. {description}"
    })

    training_data.append({
        "instruction": f"What activities are available at {name}?",
        "input": "",
        "output": activities
    })

    training_data.append({
        "instruction": f"When is the best time to visit {name}?",
        "input": "",
        "output": season
    })

with open("train.jsonl", "w", encoding="utf-8") as f:
    for row in training_data:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("train.jsonl created successfully!")