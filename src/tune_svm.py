import csv

import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline import CSV_PATH, load_table

N_TRAIN = 10_000


def load_column(name):
    with open(CSV_PATH, newline="") as f:
        return np.array([row[name] for row in csv.DictReader(f)])


def main():
    table = load_table(CSV_PATH)
    X = np.column_stack([table["edge_density"], table["brightness_std"]])
    y = table["occupied"]
    is_train = table["split"] == "train"

    groups = load_column("date")

    X, y, groups = X[is_train], y[is_train], groups[is_train]
    rng = np.random.default_rng(42)
    sample = rng.choice(len(X), N_TRAIN, replace=False)

    for kernel in ["linear", "rbf"]:
        for C in [0.1, 1, 10]:
            model = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=C))
            scores = cross_val_score(
                model, X[sample], y[sample], groups=groups[sample], cv=GroupKFold(n_splits=5)
            )
            print(f"{kernel:6}  C={C:<4}  average {scores.mean():.1%}   rounds {scores.round(3)}")


if __name__ == "__main__":
    main()
