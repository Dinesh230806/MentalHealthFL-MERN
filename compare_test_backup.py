import pandas as pd

backup_path = "ai-service/data_backup/processed/test.csv"
current_path = "ai-service/data/processed/test.csv"

backup = pd.read_csv(backup_path)
current = pd.read_csv(current_path)

print("BACKUP shape:", backup.shape)
print("CURRENT shape:", current.shape)

print("\nBACKUP columns:", backup.columns.tolist())
print("CURRENT columns:", current.columns.tolist())

common_columns = [
    col for col in ["post_id", "text", "label"]
    if col in backup.columns and col in current.columns
]

if not common_columns:
    print("\nCould not find common comparison columns.")
else:
    print("\nComparing columns:", common_columns)

    backup_records = backup[common_columns].fillna("").astype(str)
    current_records = current[common_columns].fillna("").astype(str)

    backup_records = backup_records.sort_values(
        by=common_columns
    ).reset_index(drop=True)

    current_records = current_records.sort_values(
        by=common_columns
    ).reset_index(drop=True)

    if backup_records.equals(current_records):
        print("\nPASS: Test records are identical.")
    else:
        print("\nWARNING: Test records differ.")

        backup_set = set(map(tuple, backup_records.to_numpy()))
        current_set = set(map(tuple, current_records.to_numpy()))

        print("Records only in backup:", len(backup_set - current_set))
        print("Records only in current:", len(current_set - backup_set))