import xml.etree.ElementTree as ET

import numpy as np


def load_spaces(xml_path):
    root = ET.parse(xml_path).getroot()
    spaces = []
    for space in root.findall("space"):
        occupied = space.get("occupied")

        points = [(int(p.get("x")), int(p.get("y"))) for p in space.find("contour")]
        spaces.append(
            {
                "id": int(space.get("id")),
                "occupied": int(occupied) if occupied is not None else None,
                "contour": np.array(points, dtype=np.int32),
            }
        )
    return spaces
