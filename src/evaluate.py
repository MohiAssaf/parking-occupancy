import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from baseline import CSV_PATH, load_table
from train_svm import MODEL_PATH
from tune_svm import load_column


def print_scores(name, labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    accuracy = (tp + tn) / len(labels)

    cars_found = tp / (tp + fn)
    free_found = tn / (tn + fp)

    balanced = (cars_found + free_found) / 2
    print(f"{name:14} cars {tp + fn:6,}   free {tn + fp:6,}   accuracy {accuracy:6.1%}", end="")
    print(f"   cars found {cars_found:6.1%}   free found {free_found:6.1%}", end="")
    print(f"   balanced {balanced:6.1%}")


def main():
    table = load_table(CSV_PATH)
    is_test = table["split"] == "test"
    X = np.column_stack([table["edge_density"], table["brightness_std"]])[is_test]
    y = table["occupied"][is_test]
    weather = load_column("weather")[is_test]
    lot = load_column("lot")[is_test]

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X)

    print_scores("All", y, predictions)
    for w in ["Sunny", "Cloudy", "Rainy"]:
        group = weather == w
        print_scores(w, y[group], predictions[group])

    print()
    for place in ["PUCPR", "UFPR04", "UFPR05"]:
        for w in ["Sunny", "Cloudy", "Rainy"]:
            group = (weather == w) & (lot == place)
            print_scores(f"{place} {w}", y[group], predictions[group])

    print("\nPUCPR, cloudy only")
    group = (weather == "Cloudy") & (lot == "PUCPR")
    print_scores("Our SVM", y[group], predictions[group])
    print_scores("Lazy program", y[group], np.zeros_like(y[group]))


if __name__ == "__main__":
    main()
