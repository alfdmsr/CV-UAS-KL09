import cv2
import numpy as np

from segmentation import clean, seg_otsu


def find_coin(img, coin_mm):
    if coin_mm <= 0:
        raise ValueError("coin_mm harus lebih besar dari 0")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    min_dimension = min(gray.shape)
    min_radius = max(12, int(min_dimension * 0.015))
    max_radius = int(min_dimension * 0.10)

    # Metode utama: deteksi lingkaran dari tepi gambar.
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dimension * 0.15,
        param1=100,
        param2=24,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    candidates = []
    if circles is not None:
        for cx, cy, radius in circles[0]:
            candidates.append(
                (int(round(cx)), int(round(cy)), int(round(radius)))
            )

    if not candidates:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        for threshold_mode in (
            cv2.THRESH_BINARY_INV,
            cv2.THRESH_BINARY,
        ):
            _, mask = cv2.threshold(
                blurred,
                0,
                255,
                threshold_mode + cv2.THRESH_OTSU,
            )
            mask = clean(mask)

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)

                if area < 500 or perimeter == 0:
                    continue

                circularity = 4 * np.pi * area / (perimeter ** 2)
                if circularity < 0.65:
                    continue

                (_, _), radius = cv2.minEnclosingCircle(contour)
                radius = int(round(radius))

                if not min_radius <= radius <= max_radius:
                    continue

                candidates.append(
                    (
                        int(round(np.mean(contour[:, 0, 0]))),
                        int(round(np.mean(contour[:, 0, 1]))),
                        radius,
                    )
                )

    if not candidates:
        return None

    cx, cy, radius_px = max(candidates, key=lambda item: item[2])

    if radius_px <= 0:
        return None

    mm_per_px = coin_mm / (2.0 * radius_px)
    return mm_per_px, (cx, cy, radius_px)