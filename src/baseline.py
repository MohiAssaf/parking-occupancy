import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CSV_PATH = Path("data") / "features.csv"
OUT_JSON = Path("models") / "thresholds.json"
FEATURES = ["edge_density", "brightness_std", "colour"]
N_CANDIDATES = 200


def load_table(path):
    columns = {name: [] for name in FEATURES + ["occupied", "split"]}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for name in columns:
                columns[name].append(row[name])
    table = {name: np.array(columns[name], dtype=float) for name in FEATURES}
    table["occupied"] = np.array(columns["occupied"], dtype=int)
    table["split"] = np.array(columns["split"])
    return table


def feature_matrix(table):
    return np.column_stack([table[name] for name in FEATURES])


def predict(values, threshold):
    return (values > threshold).astype(int)


def best_threshold(values, labels):
    candidates = np.linspace(values.min(), values.max(), N_CANDIDATES)
    best_t, best_acc = None, -1.0
    for t in candidates:
        acc = accuracy_score(labels, predict(values, t))

        if acc > best_acc:
            best_t, best_acc = t, acc

    return float(best_t), best_acc


def report(title, labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    print(f"\n=== {title} ===")
    print(f"  accuracy  {accuracy_score(labels, predictions):6.1%}   (all guesses that were right)")
    print(f"  precision {precision_score(labels, predictions):6.1%}   (said 'car' and was right)")
    print(f"  recall    {recall_score(labels, predictions):6.1%}   (real cars that were found)")
    print(f"  F1        {f1_score(labels, predictions):6.1%}   (balance of the two above)")
    print(f"{'':15}{'said free':>11} {'said car':>11}")
    print(f"  really free  {tn:>11,} {fp:>11,}   <- false alarms: {fp:,}")
    print(f"  really car   {fn:>11,} {tp:>11,}   <- missed cars:  {fn:,}")


def main():
    table = load_table(CSV_PATH)
    is_train = table["split"] == "train"
    is_test = ~is_train
    y_train = table["occupied"][is_train]
    y_test = table["occupied"][is_test]
    print(f"train spots: {is_train.sum():,}   test spots: {is_test.sum():,}")

    thresholds = {}
    for name in FEATURES:
        values = table[name]

        t, train_acc = best_threshold(values[is_train], y_train)
        test_pred = predict(values[is_test], t)

        report(f"{name} > {t:.3f}   (train accuracy {train_acc:.1%})", y_test, test_pred)

        thresholds[name] = t

    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(thresholds, indent=2))
    print(f"\nSaved thresholds -> {OUT_JSON}")


if __name__ == "__main__":
    main()
