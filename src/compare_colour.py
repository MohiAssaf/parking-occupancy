import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline import CSV_PATH, load_table
from tune_svm import N_TRAIN, load_column


def main():
    table = load_table(CSV_PATH)
    edges, spread = table["edge_density"], table["brightness_std"]
    colour = load_column("colour").astype(float)
    y = table["occupied"]
    dates = load_column("date")
    is_train = table["split"] == "train"

    two = np.column_stack([edges, spread])[is_train]
    three = np.column_stack([edges, spread, colour])[is_train]
    y, dates, colour = y[is_train], dates[is_train], colour[is_train]

    print(f"average colour: cars {colour[y == 1].mean():.1f}   free {colour[y == 0].mean():.1f}")

    rng = np.random.default_rng(42)
    sample = rng.choice(len(y), N_TRAIN, replace=False)

    for name, X in [("2 numbers", two), ("3 numbers", three)]:
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
        scores = cross_val_score(
            model, X[sample], y[sample], groups=dates[sample], cv=GroupKFold(n_splits=5)
        )
        print(f"{name}   average {scores.mean():.1%}   rounds {scores.round(3)}")


if __name__ == "__main__":
    main()
