import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from baseline import CSV_PATH, load_table
from evaluate import print_scores
from train_svm import MODEL_PATH, N_TRAIN
from tune_svm import load_column

HIDDEN = "PUCPR"


def main():
    table = load_table(CSV_PATH)
    X = np.column_stack([table["edge_density"], table["brightness_std"]])
    y = table["occupied"]
    is_train = table["split"] == "train"
    lot = load_column("lot")

    can_learn = is_train & (lot != HIDDEN)
    exam = ~is_train & (lot == HIDDEN)

    X_learn, y_learn = X[can_learn], y[can_learn]
    rng = np.random.default_rng(42)
    sample = rng.choice(len(X_learn), N_TRAIN, replace=False)

    new_model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    new_model.fit(X_learn[sample], y_learn[sample])

    old_model = joblib.load(MODEL_PATH)

    print("Learned from:", np.unique(lot[can_learn]))
    print("Tested on:   ", np.unique(lot[exam]))
    print_scores("Knows PUCPR", y[exam], old_model.predict(X[exam]))
    print_scores("Never seen it", y[exam], new_model.predict(X[exam]))


if __name__ == "__main__":
    main()
