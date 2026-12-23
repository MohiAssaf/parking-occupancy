import joblib
import numpy as np

from baseline import CSV_PATH, load_table
from train_svm import MODEL_PATH
from tune_svm import load_column


def main():
    table = load_table(CSV_PATH)
    is_test = table["split"] == "test"
    X = np.column_stack([table["edge_density"], table["brightness_std"]])[is_test]
    y = table["occupied"][is_test]
    lot = load_column("lot")[is_test]
    image = load_column("image")[is_test]

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X)

    for place in ["PUCPR", "UFPR04", "UFPR05"]:
        errors = []
        for name in np.unique(image[lot == place]):
            photo = (lot == place) & (image == name)
            really_free = np.sum(y[photo] == 0)
            said_free = np.sum(predictions[photo] == 0)

            error = said_free - really_free
            errors.append(error)

        errors = np.array(errors)
        lean = errors.mean()
        off_by = np.abs(errors).mean()

        spots = np.sum(lot == place) / len(errors)
        print(f"{place:7} photos {len(errors):4}   spots per photo {spots:5.1f}", end="")
        print(f"   off by {off_by:4.1f}   lean {lean:+5.1f}   worst {np.abs(errors).max():3}")


if __name__ == "__main__":
    main()
