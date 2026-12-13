import cv2 as cv
import numpy as np

PATCH_W, PATCH_H = 80, 40   # every patch gets this size


def long_side_first(contour):
    edge_01 = np.linalg.norm(contour[1] - contour[0])   # length of edge 0->1
    edge_12 = np.linalg.norm(contour[2] - contour[1])   # length of edge 1->2
    if edge_01 >= edge_12:
        return contour
    return np.roll(contour, -1, axis=0)

def extract_patch(image, contour):
    src = long_side_first(contour).astype(np.float32)   # the 4 corners in the photo
    dst = np.array([[0, 0],                              # where they should go:
                    [PATCH_W - 1, 0],
                    [PATCH_W - 1, PATCH_H - 1],
                    [0, PATCH_H - 1]], dtype=np.float32)
    matrix = cv.getPerspectiveTransform(src, dst)
    return cv.warpPerspective(image, matrix, (PATCH_W, PATCH_H))
