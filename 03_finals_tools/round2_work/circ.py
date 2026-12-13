"""Prototype: find the two transducer discs on an HC-SR04 front and measure each disc."""
import sys, cv2, numpy as np
from feat import board_mask

def norm_crop(rgb, L=400):
    m, rect, _ = board_mask(rgb)
    (cx, cy), (w, h), ang = rect
    if w < h: w, h, ang = h, w, ang + 90
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(rgb, M, rgb.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    crop = rot[max(0, y0):int(y0 + h), max(0, x0):int(x0 + w)]
    s = L / crop.shape[1]
    return cv2.resize(crop, (L, max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)

def discs(crop):
    L, Hh = crop.shape[1], crop.shape[0]
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (5, 5), 1.5)
    out = []
    for side in (0, 1):           # one disc in each half of the board
        half = g[:, side * L // 2:(side + 1) * L // 2]
        c = cv2.HoughCircles(half, cv2.HOUGH_GRADIENT, dp=1.2, minDist=L, param1=80, param2=20,
                             minRadius=int(0.13 * L), maxRadius=int(0.22 * L))
        if c is None: out.append(None); continue
        x, y, r = c[0][0]; x += side * L // 2
        mm = np.zeros(g.shape, np.uint8); cv2.circle(mm, (int(x), int(y)), int(r * 0.55), 1, -1)
        gg = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hf = np.abs(gg - cv2.GaussianBlur(gg, (0, 0), 2.0))
        v = gg[mm > 0]
        out.append(dict(x=int(x), y=int(y), r=int(r), mean=float(v.mean()), std=float(v.std()), hf=float(hf[mm > 0].mean())))
    return out
