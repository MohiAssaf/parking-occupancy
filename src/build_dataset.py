import csv
import time
from pathlib import Path

import cv2 as cv

from features import colour_strength, extract_features
from patches import extract_patch
from pklot import load_spaces

DATASET_DIR = Path.home() / "datasets" / "PKLot" / "PKLot"
OUT_CSV = Path("data") / "features.csv"
LOTS = ["UFPR04", "UFPR05", "PUCPR"]
EVERY_NTH_IMAGE = 4
TEST_EVERY_NTH_DAY = 3

COLUMNS = [
    "lot",
    "weather",
    "date",
    "image",
    "space_id",
    "occupied",
    "split",
    "edge_density",
    "brightness_std",
    "colour",
]


def day_splits(lot_dir):
    dates = sorted({folder.name for folder in lot_dir.glob("*/*") if folder.is_dir()})
    splits = {}
    for i, date in enumerate(dates):
        if i % TEST_EVERY_NTH_DAY == 0:
            splits[date] = "test"
        else:
            splits[date] = "train"

    return splits


def rows_for_image(image_path, lot, split):
    xml_path = image_path.with_suffix(".xml")
    if not xml_path.exists():
        return []
    image = cv.imread(str(image_path))
    if image is None:
        return []

    weather = image_path.parent.parent.name
    date = image_path.parent.name

    rows = []

    for space in load_spaces(xml_path):
        if space["occupied"] is None:
            continue

        patch = extract_patch(image, space["contour"])
        edge, spread = extract_features(patch)
        rows.append(
            {
                "lot": lot,
                "weather": weather,
                "date": date,
                "image": image_path.name,
                "space_id": space["id"],
                "occupied": space["occupied"],
                "split": split,
                "edge_density": round(edge, 4),
                "brightness_std": round(spread, 2),
                "colour": round(colour_strength(patch), 4),
            }
        )

    return rows


def main():
    OUT_CSV.parent.mkdir(exist_ok=True)
    start = time.time()
    n_images = n_rows = 0

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

        for lot in LOTS:
            lot_dir = DATASET_DIR / lot
            splits = day_splits(lot_dir)
            images = sorted(lot_dir.glob("*/*/*.jpg"))[::EVERY_NTH_IMAGE]
            print(f"{lot}: {len(images)} photos from {len(splits)} days")

            for image_path in images:
                rows = rows_for_image(image_path, lot, splits[image_path.parent.name])
                writer.writerows(rows)
                n_images += 1
                n_rows += len(rows)
                if n_images % 500 == 0:
                    print(f"  ... {n_images} photos, {n_rows} spaces, {time.time() - start:.0f}s")

    print(f"Done: {n_images} photos, {n_rows} spaces -> {OUT_CSV} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
