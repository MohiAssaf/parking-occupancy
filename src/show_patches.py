import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from patches import extract_patch
from pklot import load_spaces

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


def label_colour(occupied):
    if occupied == 1:
        return RED
    elif occupied == 0:
        return GREEN
    else:
        return YELLOW


def make_grid(patches, cols=10):
    patches = list(patches)                  # copy, so we don't change the caller's list
    blank = np.zeros_like(patches[0])        # a black image of the same size
    while len(patches) % cols != 0:          # fill the last row with black images
        patches.append(blank)
    rows = [np.hstack(patches[i:i + cols]) for i in range(0, len(patches), cols)]
    return np.vstack(rows)                   # hstack = side by side, vstack = on top of each other


if __name__ == "__main__":
    image_path = Path(sys.argv[1])
    image = cv.imread(str(image_path))
    spaces = load_spaces(image_path.with_suffix(".xml"))

    framed = []
    for space in spaces:
        patch = extract_patch(image, space["contour"])
        framed_patch = cv.copyMakeBorder(
            patch,
            3, 3, 3, 3,
            cv.BORDER_CONSTANT,
            value=label_colour(space["occupied"])
            )
        framed.append(framed_patch)

    grid = make_grid(framed)
    out_path = Path("outputs") / f"patches_{image_path.stem}.jpg"
    cv.imwrite(str(out_path), grid)
    print(f"{len(framed)} patches of {framed[0].shape[1]}x{framed[0].shape[0]} px -> {out_path}")
