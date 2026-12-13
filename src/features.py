import cv2 as cv
import numpy as np

BLUR_KSIZE = 5
CANNY_LOW, CANNY_HIGH = 50, 150


def to_gray_blurred(patch):
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    return cv.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)


def edge_density(gray):
    edges = cv.Canny(gray, CANNY_LOW, CANNY_HIGH)
    pixel_count = np.count_nonzero(edges)

    return pixel_count / edges.size


def brightness_std(gray):
    return float(np.std(gray))


def extract_features(patch):
    gray = to_gray_blurred(patch)
    return [edge_density(gray), brightness_std(gray)]
