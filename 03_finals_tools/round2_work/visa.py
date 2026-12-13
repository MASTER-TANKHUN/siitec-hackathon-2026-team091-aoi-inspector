"""VisA pcb1-4 relabelled to the round-2 classes, split 75% train / 25% test (stratified, seed 0),
cropped to the board at 640x480 like the organizer's practice pictures."""
import csv, random
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent.parent / "visa" / "raw"
TYPE = {"pcb1": "front", "pcb2": "back", "pcb3": "irmod", "pcb4": "fc75"}
# in-scope missing parts, read by eye from every VisA 'missing' picture with its mask (see visa sheets)
NG = {"pcb1": ("grille", "040 041 043 044 045 046 050 054 055 059"),
      "pcb2": ("ic", "040 041 042 044 046"),
      "pcb3": ("ir", "043 044 047 048 050 052"),
      "pcb4": ("usb", "045 049 052 053 057 062 065 068 073 089")}
N_NORMAL = None     # ใช้บอร์ดปกติทั้งหมด (~1000 ต่อแบบ)


def table():
    rows = []
    for p, t in TYPE.items():
        cls, ids = NG[p]
        ids = set(ids.split())
        for r in csv.DictReader(open(ROOT / p / "image_anno.csv")):
            name = r["image"].split("/")[-1][:-4]
            if r["label"] == "normal":
                rows.append((p, t, "ok", r["image"]))
            elif "Anomaly" in r["image"] and name in ids:
                rows.append((p, t, cls, r["image"]))
    return rows


def split():
    rng = random.Random(0)
    groups = {}
    for r in table():
        groups.setdefault((r[0], r[2]), []).append(r)
    out = {"train": [], "test": []}
    for k in sorted(groups):
        g = sorted(groups[k], key=lambda r: r[3])
        rng.shuffle(g)
        if k[1] == "ok":
            g = g[:N_NORMAL] if N_NORMAL else g
        cut = round(len(g) * 0.75)
        out["train"] += g[:cut]
        out["test"] += g[cut:]
    return out


def board_crop(bgr, margin=1.35):
    """crop to the board (+ margin) at 4:3, 640x480 — like pictures/NN_*.jpg
    board = largest blue blob; the 4:3 window is slid back inside the photo instead of being cut"""
    small = cv2.resize(bgr, None, fx=0.25, fy=0.25)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (85, 60, 40), (125, 255, 255))
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w0, h0 = st[i, :4] * 4
    cx, cy = x + w0 / 2, y + h0 / 2
    H, W = bgr.shape[:2]
    w = min(max(w0, h0 * 4 / 3) * margin, W, H * 4 / 3)
    h = w * 3 / 4
    a = int(min(max(0, cx - w / 2), W - w))
    b = int(min(max(0, cy - h / 2), H - h))
    c = bgr[b:b + int(h), a:a + int(w)]
    return cv2.resize(c, (640, 480), interpolation=cv2.INTER_AREA)


def items(which):
    for p, t, cls, path in split()[which]:
        img = cv2.cvtColor(board_crop(cv2.imread(str(ROOT / path)), 2.0 if t == "irmod" else 1.35), cv2.COLOR_BGR2RGB)
        yield f"{p}/{path.split('/')[-1]}", t, cls, img


if __name__ == "__main__":
    s = split()
    for k, v in s.items():
        from collections import Counter
        print(k, len(v), sorted(Counter((r[1], r[2]) for r in v).items()))
