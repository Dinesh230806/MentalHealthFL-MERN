
import csv
from pathlib import Path

DATA_DIR = (
    Path(__file__).resolve().parent
    / "ai-service"
    / "data"
    / "processed"
)

def load_csv(filename):
    path = DATA_DIR / filename

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

train = load_csv("train.csv")
validation = load_csv("validation.csv")
test = load_csv("test.csv")

def find_overlaps(first, second, first_name, second_name):
    second_texts = {}

    for row in second:
        second_texts.setdefault(row["text"], []).append(row)

    matches = []

    for row in first:
        if row["text"] in second_texts:
            for other in second_texts[row["text"]]:
                matches.append((row, other))

    print(f"\n{first_name} vs {second_name}")
    print("Exact text matches:", len(matches))

    for index, (a, b) in enumerate(matches, start=1):
        print(f"\nMatch {index}")
        print("First post ID:", a["post_id"])
        print("Second post ID:", b["post_id"])
        print("First label:", a["label"], a["label_name"])
        print("Second label:", b["label"], b["label_name"])
        print("First subreddit:", a["subreddit"])
        print("Second subreddit:", b["subreddit"])
        print("First confidence:", a["confidence"])
        print("Second confidence:", b["confidence"])
        print("Text:", a["text"][:250], "...")

find_overlaps(train, test, "TRAIN", "TEST")
find_overlaps(validation, test, "VALIDATION", "TEST")
find_overlaps(train, validation, "TRAIN", "VALIDATION")

print("\nDataset audit completed.")
print("No dataset files were modified.")
