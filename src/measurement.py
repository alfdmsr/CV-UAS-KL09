import cv2
import numpy as np

def measure_cube(mask, mm_per_px):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_a = None, 0
    for c in cnts:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if p == 0 or a < 500: continue
        if 4 * np.pi * a / p**2 > 0.85: continue   # lewati koin
        if a > best_a: best, best_a = c, a
    if best is None: return None
    (w, h) = cv2.minAreaRect(best)[1]
    return max(w, h) * mm_per_px, min(w, h) * mm_per_px, best