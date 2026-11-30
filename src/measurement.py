import cv2
import numpy as np


def measure_cube(mask, mm_per_px, coin_radius_px):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    coin_diameter_px = 2.0 * coin_radius_px
    expected_cube_area = coin_diameter_px ** 2

    candidates = []

    image_height, image_width = mask.shape[:2]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= 0:
            continue

        rectangle = cv2.minAreaRect(contour)
        side_a_px, side_b_px = rectangle[1]

        if side_a_px <= 0 or side_b_px <= 0:
            continue

        short_side = min(side_a_px, side_b_px)
        long_side = max(side_a_px, side_b_px)
        aspect_ratio = long_side / short_side

        if aspect_ratio > 1.5:
            continue

        area_ratio = area / expected_cube_area
        if not 0.20 <= area_ratio <= 2.5:
            continue

        center_x, center_y = rectangle[0]

        if not (
            image_width * 0.10 < center_x < image_width * 0.90
            and image_height * 0.10 < center_y < image_height * 0.90
        ):
            continue

        score = abs(np.log(area_ratio)) + (aspect_ratio - 1.0)
        candidates.append((score, contour, rectangle))

    if not candidates:
        return None

    _, contour, rectangle = min(candidates, key=lambda item: item[0])

    side_a_px, side_b_px = rectangle[1]
    length_mm = max(side_a_px, side_b_px) * mm_per_px
    width_mm = min(side_a_px, side_b_px) * mm_per_px

    box = cv2.boxPoints(rectangle).astype(np.int32)

    return length_mm, width_mm, box