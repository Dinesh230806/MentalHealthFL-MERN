
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "ai-service" / "data"

CLIENT_DOMAINS = {
    "client_1": "abuse",
    "client_2": "anxiety",
    "client_3": "financial",
    "client_4": "ptsd",
    "client_5": "social",
}

processed = DATA / "processed"

train = pd.read_csv(processed / "train.csv")
test = pd.read_csv(processed / "test.csv")
validation = pd.read_csv(processed / "validation.csv")

print("CENTRAL DATASET COUNTS")
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\nDUPLICATE RECORD OWNERSHIP")

matches = train.merge(
    test,
    on="text",
    suffixes=("_train", "_test")
)

for _, row in matches.iterrows():
    train_client = next(
        (c for c, d in CLIENT_DOMAINS.items()
         if d == row["domain_train"]),
        "Unknown"
    )

    test_client = next(
        (c for c, d in CLIENT_DOMAINS.items()
         if d == row["domain_test"]),
        "Unknown"
    )

    print("\nText match:")
    print("Training post:", row["post_id_train"])
    print("Test post:", row["post_id_test"])
    print("Training client:", train_client)
    print("Test client:", test_client)
    print("Training label:", row["label_train"])
    print("Test label:", row["label_test"])

print("\nINDIVIDUAL CLIENT CHECK")

total_train = 0
total_val = 0
total_test = 0

for client_id in CLIENT_DOMAINS:
    folder = DATA / "clients" / client_id

    c_train = pd.read_csv(folder / "train.csv")
    c_val = pd.read_csv(folder / "validation.csv")
    c_test = pd.read_csv(folder / "test.csv")

    overlap = len(set(c_train["text"]) & set(c_test["text"]))

    total_train += len(c_train)
    total_val += len(c_val)
    total_test += len(c_test)

    print(
        client_id,
        "| Train:", len(c_train),
        "| Validation:", len(c_val),
        "| Test:", len(c_test),
        "| Local overlap:", overlap
    )

print("\nPARTITION COVERAGE")
print("Client train total:", total_train)
print("Client validation total:", total_val)
print("Client test total:", total_test)

print("\nExpected central totals:")
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\nAudit completed. No files were modified.")
