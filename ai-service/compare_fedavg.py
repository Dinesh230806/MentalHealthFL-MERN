
import json

files = [
    "experiments/federated_fedavg_metrics_5round_baseline.json",
    "experiments/federated_fedavg_metrics_10round_best_round3.json"
]

for file in files:
    with open(file, "r") as f:
        data = json.load(f)

    print("\n==========", file, "==========")
    print("Device:", data.get("device"))
    print("Best round:", data.get("best_round"))
    print("Runtime:", data.get("total_runtime_seconds"))

    print("\nRound | Loss | Accuracy | Precision | Recall | F1")

    for r in data.get("rounds_history", []):
        m = r["global_val_metrics"]
        print(
            r["round"],
            m["loss"],
            m["accuracy"],
            m["precision"],
            m["recall"],
            m["f1"]
        )

    print("\nTest/evaluation keys:")
    for key, value in data.items():
        if "test" in key.lower() or "evaluation" in key.lower():
            print(key, str(value)[:2000])
