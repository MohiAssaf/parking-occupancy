import argparse
import sys
from pathlib import Path

import cv2 as cv
import joblib

from features import extract_features
from patches import extract_patch
from pklot import load_spaces

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "svm.joblib"
OUT_DIR = PROJECT_DIR / "outputs"

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def load_inputs(image_path):
    xml_path = image_path.with_suffix(".xml")
    for path in [image_path, xml_path, MODEL_PATH]:
        if not path.is_file():
            sys.exit(f"File not found: {path}")
    image = cv.imread(str(image_path))
    if image is None:
        sys.exit(f"Not a readable photo: {image_path}")
    spaces = load_spaces(xml_path)
    if not spaces:
        sys.exit(f"No parking spots in: {xml_path}")
    return image, spaces


def classify_spots(image, spaces, model):
    features = [extract_features(extract_patch(image, space["contour"])) for space in spaces]
    predictions = model.predict(features)
    return [int(p) for p in predictions]


def draw_result(image, spaces, predictions, check):
    for space, pred in zip(spaces, predictions, strict=True):
        colour = RED if pred == 1 else GREEN
        cv.polylines(image, [space["contour"]], True, colour, 2)

        is_mistake = check and space["occupied"] is not None and space["occupied"] != pred
        if is_mistake:
            cx, cy = (int(v) for v in space["contour"].mean(axis=0))
            cv.putText(image, "X", (cx - 8, cy + 8), cv.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)

    text = f"Free {predictions.count(0)} / Total {len(predictions)}"
    cv.rectangle(image, (10, 10), (340, 55), BLACK, -1)
    cv.putText(image, text, (20, 45), cv.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)
    return image


def main():
    parser = argparse.ArgumentParser(description="Find free and occupied parking spots in a photo.")
    parser.add_argument("photo", type=Path, help="a .jpg photo with an .xml file of the same name")
    parser.add_argument("--check", action="store_true", help="compare with the answers in the XML")
    args = parser.parse_args()

    image, spaces = load_inputs(args.photo)
    predictions = classify_spots(image, spaces, joblib.load(MODEL_PATH))
    print(f"Free {predictions.count(0)}, occupied {predictions.count(1)}, total {len(spaces)}")

    if args.check:
        known = [i for i, space in enumerate(spaces) if space["occupied"] is not None]
        correct = sum(predictions[i] == spaces[i]["occupied"] for i in known)
        print(f"Checked against the XML: {correct} of {len(known)} correct")

    OUT_DIR.mkdir(exist_ok=True)
    name = "checked" if args.check else "result"
    out_path = OUT_DIR / f"{name}_{args.photo.stem}.jpg"
    cv.imwrite(str(out_path), draw_result(image, spaces, predictions, args.check))
    print("Saved", out_path)


if __name__ == "__main__":
    main()
