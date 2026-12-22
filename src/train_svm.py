from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline import CSV_PATH, load_table, report

N_TRAIN = 10_000
MODEL_PATH = Path("models") / "svm.joblib"


def main():
    table = load_table(CSV_PATH)

    X = np.column_stack([table["edge_density"], table["brightness_std"]])
    y = table["occupied"]

    is_train = table["split"] == "train"
    X_train, y_train = X[is_train], y[is_train]
    X_test, y_test = X[~is_train], y[~is_train]

    print("train:", X_train.shape, " test:", X_test.shape)

    rng = np.random.default_rng(42)
    sample = rng.choice(len(X_train), N_TRAIN, replace=False)

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    model.fit(X_train[sample], y_train[sample])

    test_predictions = model.predict(X_test)
    report("SVM", y_test, test_predictions)

    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()
