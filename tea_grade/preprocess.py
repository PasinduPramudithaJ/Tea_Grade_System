"""Tea-liquor image preprocessing for the testing UI.

find_tea_circle / remove_reflection / crop_circle follow the existing app.py so a
photo goes through the same pipeline the training images did. Two deliberate
differences: the centre fill is vectorised (the original looped over every
pixel in Python) and uses a fixed random seed so the same photo always gives
the same prediction.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np
from PIL import Image


def find_tea_circle(img):
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    blurred = cv2.GaussianBlur(lab[:, :, 2], (9, 9), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, 2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 0.01 * h * w:
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))
            r = max(5, min(r, cx, cy, w - cx - 1, h - cy - 1))
            return cx, cy, r
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(h, w) // 4,
                               param1=80, param2=40, minRadius=min(h, w) // 8, maxRadius=0)
    if circles is not None:
        x, y, r = max(np.round(circles[0]).astype(int), key=lambda c: c[2])
        r = max(5, min(r, x, y, w - x - 1, h - y - 1))
        return int(x), int(y), int(r)
    return None


def remove_reflection(img, circle_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    spec = cv2.bitwise_and(cv2.inRange(v, 220, 255), cv2.inRange(s, 0, 60))
    spec = cv2.bitwise_and(spec, circle_mask)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    spec = cv2.morphologyEx(spec, cv2.MORPH_OPEN, k, 1)
    spec = cv2.morphologyEx(spec, cv2.MORPH_CLOSE, k, 1)
    if np.count_nonzero(spec) == 0:
        return img
    return cv2.inpaint(img, spec, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def crop_circle(img, x, y, r):
    """Returns a BGRA crop; alpha marks the 80 % disc that is treated as liquor."""
    img = img.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (x, y), int(0.80 * r), 255, -1)

    inner_radius = int(r * 0.42)
    ring = np.zeros((h, w), np.uint8)
    cv2.circle(ring, (x, y), inner_radius + 15, 255, -1)
    cv2.circle(ring, (x, y), inner_radius, 0, -1)
    ring = cv2.bitwise_and(ring, mask)
    ring_pixels = img[ring == 255]

    inner = np.zeros((h, w), np.uint8)
    cv2.circle(inner, (x, y), inner_radius, 255, -1)
    sel = inner == 255
    if len(ring_pixels) > 0:
        rng = np.random.default_rng(0)
        img[sel] = ring_pixels[rng.integers(0, len(ring_pixels), size=int(sel.sum()))]
    else:
        img[sel] = (128, 90, 60)

    cleaned = remove_reflection(img, mask)
    b, g, rch = cv2.split(cleaned)
    rgba = cv2.merge([b, g, rch, mask])
    return rgba[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)]


def prepare_image(img_bgr, mode="raw", max_side=1280):
    """Returns dict(pil, crop_png, circle, swatch, size).

    mode "raw": detect the cup, crop it and clean reflections (phone / camera photo).
    mode "preprocessed": use the image exactly as it is (already cropped).
    """
    if mode not in ("raw", "preprocessed"):
        raise ValueError("Image type must be 'raw' or 'preprocessed'.")
    h, w = img_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:                              # detection on 12 MP photos is needlessly slow
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]

    if mode == "raw":
        if cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).std() < 6:
            raise ValueError("The image is almost one flat colour, so no tea cup can be found in it.")
        circle = find_tea_circle(img_bgr)
        if circle is None:
            raise ValueError("No tea cup detected. Use a top-down photo with the cup filling "
                             "most of the frame, or switch to 'Already cropped'.")
        x, y, r = circle
        rgba = crop_circle(img_bgr, x, y, r)
        rgb = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGB)
        visible = rgba[:, :, 3] > 0
        crop_png = cv2.imencode(".png", rgba)[1].tobytes()
        circle_info = dict(x=x / w, y=y / h, r=r / max(w, h), w=w, h=h)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        visible = np.ones(rgb.shape[:2], bool)
        crop_png = cv2.imencode(".png", img_bgr)[1].tobytes()
        circle_info = None

    mean = rgb[visible].mean(axis=0) if visible.any() else rgb.reshape(-1, 3).mean(axis=0)
    swatch = "#{:02x}{:02x}{:02x}".format(*[int(round(c)) for c in mean])
    return dict(pil=Image.fromarray(rgb), crop_png=crop_png, circle=circle_info,
                swatch=swatch, size=(w, h))


def png_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
