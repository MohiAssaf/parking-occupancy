import joblib
import numpy as np

from baseline import CSV_PATH, load_table
from build_dataset import DATASET_DIR
from train_svm import MODEL_PATH
from tune_svm import load_column


def main():
    table = load_table(CSV_PATH)
    is_test = table["split"] == "test"
    X = np.column_stack([table["edge_density"], table["brightness_std"]])[is_test]
    y = table["occupied"][is_test]
    lot = load_column("lot")[is_test]
    weather = load_column("weather")[is_test]
    date = load_column("date")[is_test]
    image = load_column("image")[is_test]

    predictions = joblib.load(MODEL_PATH).predict(X)

    for place in ["PUCPR", "UFPR04", "UFPR05"]:
        photos = []
        for name in np.unique(image[lot == place]):
            photo = (lot == place) & (image == name)
            cars = np.sum(y[photo] == 1)
            free = np.sum(y[photo] == 0)

            wrong = np.sum(predictions[photo] != y[photo])

            path = DATASET_DIR / place / weather[photo][0] / date[photo][0] / name
            photos.append((wrong, -min(cars, free), cars, free, str(path)))

        photos.sort()
        print(f"\n{place}")
        chosen = {"best": photos[0], "typical": photos[len(photos) // 2], "worst": photos[-1]}
        for title, (wrong, _, cars, free, path) in chosen.items():
            print(f"{title:8} wrong {wrong:3} of {cars + free:3}   cars {cars:3}   free {free:3}")
            print(f"         {path}")


if __name__ == "__main__":
    main()
