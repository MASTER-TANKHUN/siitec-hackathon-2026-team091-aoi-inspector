"""Rotation-free OpenCV features of one board (prototype; becomes script.py logic later)."""
import cv2, numpy as np

def board_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (85, 70, 40), (118, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue)
    if n < 2: return None, None, hsv
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnt = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    hull = cv2.convexHull(cnt)
    m = np.zeros(blue.shape, np.uint8); cv2.fillPoly(m, [hull], 1)
    return m, cv2.minAreaRect(hull), hsv

def feats(rgb):
    m, rect, hsv = board_mask(rgb)
    if m is None: return None
    (cx, cy), (w, h), ang = rect
    A = m.sum()
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    inb = m > 0
    blue = inb & (H >= 85) & (H <= 118) & (S > 70)
    dark = inb & (V < 70)
    white = inb & (S < 60) & (V > 150)
    lightblue = inb & (H >= 85) & (H <= 118) & (S > 40) & (S < 150) & (V > 170)
    return dict(aspect=max(w, h) / max(1, min(w, h)), fill=blue.sum() / A, dark=dark.sum() / A,
                white=white.sum() / A, lblue=lightblue.sum() / A, area=A / m.size)
