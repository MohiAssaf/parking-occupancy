import sys
import time
from pathlib import Path

import cv2 as cv
import joblib
import numpy as np

from features import extract_features
from patches import extract_patch
from pklot import load_spaces
from train_svm import MODEL_PATH

N_RUNS = 20
JOBS = ["1 load", "2 cut out", "3 three numbers", "4 SVM", "SVM all at once"]


def main():
    image_path = Path(sys.argv[1])
    model = joblib.load(MODEL_PATH)

    runs = []
    for _ in range(N_RUNS):
        t = [time.perf_counter()]
        image = cv.imread(str(image_path))
        spaces = load_spaces(image_path.with_suffix(".xml"))
        t.append(time.perf_counter())
        patches = [extract_patch(image, space["contour"]) for space in spaces]
        t.append(time.perf_counter())
        features = [extract_features(patch) for patch in patches]
        t.append(time.perf_counter())
        for one_spot in features:
            model.predict([one_spot])
        t.append(time.perf_counter())
        model.predict(features)
        t.append(time.perf_counter())
        runs.append(np.diff(t) * 1000)

    runs = np.array(runs)

    typical = np.median(runs, axis=0)

    print(f"{len(spaces)} spots, {N_RUNS} runs")
    for job, ms in zip(JOBS, typical, strict=True):
        print(f"{job:16} {ms:8.2f} ms")
    print(f"{'app (jobs 1-4)':16} {typical[:4].sum():8.2f} ms")


if __name__ == "__main__":
    main()
