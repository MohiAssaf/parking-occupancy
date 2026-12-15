import json
import sys
from pathlib import Path

import cv2 as cv

from features import extract_features
from patches import extract_patch
from pklot import load_spaces

THRESHOLDS_JSON = Path("models") / "thresholds.json"
FEATURE = "brightness_std"
FEATURE_INDEX = {"edge_density": 0, "brightness_std": 1}

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def classify_spot(image, contour, threshold):
    patch = extract_patch(image, contour)
    features = extract_features(patch)
    value = features[FEATURE_INDEX[FEATURE]]

    return int(value > threshold)


def draw_result(image, spaces, predictions):
    for space, pred in zip(spaces, predictions, strict=True):
        colour = RED if pred == 1 else GREEN
        cv.polylines(image, [space["contour"]], True, colour, 2)

        is_mistake = space["occupied"] is not None and space["occupied"] != pred
        if is_mistake:
            cx, cy = (int(v) for v in space["contour"].mean(axis=0))
            cv.putText(image, "X", (cx - 8, cy + 8), cv.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)

    text = f"Free {predictions.count(0)} / Total {len(predictions)}"
    cv.rectangle(image, (10, 10), (340, 55), BLACK, -1)
    cv.putText(image, text, (20, 45), cv.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)
    return image


def main():
    image_path = Path(sys.argv[1])
    image = cv.imread(str(image_path))
    spaces = load_spaces(image_path.with_suffix(".xml"))
    threshold = json.loads(THRESHOLDS_JSON.read_text())[FEATURE]

    predictions = [classify_spot(image, space["contour"], threshold) for space in spaces]

    pairs = [
        (s["occupied"], p)
        for s, p in zip(spaces, predictions, strict=True)
        if s["occupied"] is not None
    ]
    n_correct = sum(1 for truth, pred in pairs if truth == pred)

    print(f"Rule: {FEATURE} > {threshold:.3f}")
    print(f"Predicted: {predictions.count(1)} occupied, {predictions.count(0)} free")
    if pairs:
        print(
            f"Checked against XML: {n_correct}/{len(pairs)} correct ({n_correct / len(pairs):.1%})"
        )

    result = draw_result(image.copy(), spaces, predictions)
    out_path = Path("outputs") / f"predict_{image_path.stem}.jpg"
    cv.imwrite(str(out_path), result)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
