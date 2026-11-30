from src.segmentation import clean, seg_otsu
import cv2
import numpy as np

def find_coin(img, coin_mm):
    m = clean(seg_otsu(img))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if a < 500 or p == 0: continue
        circ = 4 * np.pi * a / p**2
        if circ > 0.85:
            (_, _), r = cv2.minEnclosingCircle(c)
            return coin_mm / (2 * r)      # mm per piksel
    return None       