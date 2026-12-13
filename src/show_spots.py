import sys
from pathlib import Path

import cv2 as cv

from pklot import load_spaces

GREEN = (0, 255, 0)  # empty
RED = (0, 0, 255)  # occupied
YELLOW = (0, 255, 255)  # no label


def draw_spaces(image, spaces):
    for space in spaces:
        if space["occupied"] == 1:
            colour = RED
        elif space["occupied"] == 0:
            colour = GREEN
        else:
            colour = YELLOW

        cv.polylines(image, [space["contour"]], True, colour, 2)
    return image


if __name__ == "__main__":
    image_path = Path(sys.argv[1])
    xml_path = image_path.with_suffix(".xml")  # same name, .xml instead of .jpg

    image = cv.imread(str(image_path))
    spaces = load_spaces(xml_path)

    n_occ = sum(1 for s in spaces if s["occupied"] == 1)
    n_free = sum(1 for s in spaces if s["occupied"] == 0)
    n_none = sum(1 for s in spaces if s["occupied"] is None)
    print(f"{len(spaces)} spaces: {n_occ} occupied, {n_free} free, {n_none} unlabelled")

    result = draw_spaces(image.copy(), spaces)
    out_path = Path("outputs") / f"spots_{image_path.stem}.jpg"
    cv.imwrite(str(out_path), result)
    print("Saved", out_path)
