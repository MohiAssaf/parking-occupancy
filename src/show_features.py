import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from features import CANNY_HIGH, CANNY_LOW, brightness_std, edge_density, to_gray_blurred
from patches import extract_patch
from pklot import load_spaces
from show_patches import label_colour, make_grid

if __name__ == "__main__":
    image_path = Path(sys.argv[1])
    image = cv.imread(str(image_path))
    spaces = load_spaces(image_path.with_suffix(".xml"))

    rows = []
    edge_tiles = []

    print(f"{'id':>4} {'label':>8} {'edges':>7} {'spread':>7}")
    for space in spaces:
        if space["occupied"] is None:
            continue
        gray = to_gray_blurred(extract_patch(image, space["contour"]))
        ed, sd = edge_density(gray), brightness_std(gray)
        rows.append((space["occupied"], ed, sd))

        label = "occupied" if space["occupied"] == 1 else "free"
        print(f"{space['id']:>4} {label:>8} {ed * 100:>6.1f}% {sd:>7.1f}")

        edges = cv.Canny(gray, CANNY_LOW, CANNY_HIGH)
        tile = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)
        colour = label_colour(space["occupied"])
        edge_tiles.append(cv.copyMakeBorder(tile, 3, 3, 3, 3, cv.BORDER_CONSTANT, value=colour))

    print()
    for value, name in [(1, "occupied"), (0, "free")]:
        group = [r for r in rows if r[0] == value]
        if group:
            mean_ed = np.mean([r[1] for r in group]) * 100
            mean_sd = np.mean([r[2] for r in group])
            print(
                f"{name:>8}: {len(group):3d} spots   "
                f"avg edges {mean_ed:5.1f}%   avg spread {mean_sd:5.1f}"
            )
    out_path = Path("outputs") / f"edges_{image_path.stem}.jpg"
    cv.imwrite(str(out_path), make_grid(edge_tiles))
    print("Saved", out_path)
