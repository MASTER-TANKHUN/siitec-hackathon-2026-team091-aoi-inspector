"""Make a picture look like the contest: the board photo printed on paper, laid under a webcam (640x480).
print: duller colours, gamma, colour cast, slight blur; card: white paper border; desk: any colour;
camera: any rotation, small tilt, distance (board 160-420 px long), noise, JPEG."""
import cv2, numpy as np


def contest_view(rgb, rng, strength=1.0):
    s = strength
    img = rgb.astype(np.float32) / 255
    # --- printer ---
    gray = img.mean(2, keepdims=True)
    img = gray + (img - gray) * rng.uniform(1 - 0.35 * s, 1.0)              # duller colours
    img = np.clip(img * rng.uniform(1 - 0.12 * s, 1 + 0.12 * s, 3), 0, 1)    # colour cast
    img = img ** rng.uniform(1 - 0.25 * s, 1 + 0.25 * s)                      # gamma
    img = 0.03 * s + img * (1 - 0.08 * s)                                     # ink never fully black / paper never pure white
    # --- card: picture + white border ---
    h, w = img.shape[:2]
    b = int(0.08 * w)
    card = np.ones((h + 2 * b, w + 2 * b, 3), np.float32) * rng.uniform(0.85, 1.0)
    card[b:b + h, b:b + w] = img
    # --- camera: size, rotation, tilt, desk ---
    target = rng.uniform(250, 600)                                            # card long side in pixels
    sc = target / max(card.shape[:2])
    card = cv2.resize(card, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ch, cw = card.shape[:2]
    W, H = 640, 480
    desk = np.ones((H, W, 3), np.float32) * rng.uniform(0.15, 0.85, 3)
    ang = rng.uniform(0, 360)
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    bw, bh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
    if bw > W or bh > H:                                                      # keep the whole card in view
        f = min(W / bw, H / bh) * 0.95
        card = cv2.resize(card, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ch, cw = card.shape[:2]
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0)
        bw, bh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
    cx, cy = rng.uniform(bw / 2, W - bw / 2), rng.uniform(bh / 2, H - bh / 2)
    M[0, 2] += cx - cw / 2
    M[1, 2] += cy - ch / 2
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    dst = cv2.transform(src[None], M)[0]
    dst += rng.normal(0, 0.02 * s * min(cw, ch), dst.shape).astype(np.float32)  # tilt
    P = cv2.getPerspectiveTransform(src, dst)
    mask = cv2.warpPerspective(np.ones((ch, cw), np.float32), P, (W, H))
    warped = cv2.warpPerspective(card, P, (W, H), flags=cv2.INTER_LINEAR)
    out = desk * (1 - mask[..., None]) + warped * mask[..., None]
    # --- light + lens + sensor ---
    yy, xx = np.mgrid[0:H, 0:W]
    lx, ly = rng.uniform(0, W), rng.uniform(0, H)
    light = 1 - 0.25 * s * rng.uniform() * np.hypot(xx - lx, yy - ly) / np.hypot(W, H)
    out = out * light[..., None] * rng.uniform(1 - 0.2 * s, 1 + 0.15 * s)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.3 + 1.0 * s))
    out = out + rng.normal(0, rng.uniform(0.005, 0.005 + 0.02 * s), out.shape)
    out = np.clip(out * 255, 0, 255).astype(np.uint8)
    q = int(rng.uniform(55, 90))
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)
    return out
