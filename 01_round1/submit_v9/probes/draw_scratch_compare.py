"""Draw train_0140#3 side by side with the hardest false-positive scratch candidates from probe_scratch_5orient
so we can visually compare whether there is a genuine physical distinction."""
import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
from mass_p10 import cands, TR, DEV, so

PT = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
OUT = Path(r"D:\_siit_hack2026\round1_work\submit_v9\figs\compare_scratch_0140.png")

# Pick specific images to inspect: train_0140 (POS #8 + NEG #5), train_0134 (NEG), train_0105 (NEG), dev0_0186 (NEG), dev_r270_0161 (good nut FP!)
items = [
    ("TR r0 0140 POS #8", TR, "train_0140.jpg", [343, 492, 503, 626]),
    ("TR r0 0140 NEG #5", TR, "train_0140.jpg", [112, 47, 435, 227]),
    ("TR r0 0134 NEG", TR, "train_0134.jpg", None),
    ("TR r0 0105 NEG", TR, "train_0105.jpg", None),
    ("DV r0 0186 NEG", DEV["r0"], "bench_0186.jpg", None),
    ("DV r270 0161 GOOD", DEV["r270"], "bench_0161.jpg", None),
]

tiles = []
for title, b, fname, box in items:
    C = cands(b, PT)
    idx = [k for k, r in enumerate(b.records) if r["file"] == fname][0]
    r, c = b.records[idx], C[idx]
    img = so.read_rgb(Path(b.folder) / fname)
    H, W = img.shape[:2]
    if box is None:
        # Pick top non-GT scratch candidate
        def iou(a, bb):
            w = max(0, min(a[2], bb[2]) - max(a[0], bb[0])); h = max(0, min(a[3], bb[3]) - max(a[1], bb[1])); I = w*h
            return I / ((a[2]-a[0])*(a[3]-a[1]) + (bb[2]-bb[0])*(bb[3]-bb[1]) - I + 1e-9)
        gts = [g["box"] for g in r["boxes"]]
        c_sc = [d for d in c if d["label"] == "metal_nut_scratch" and not any(iou(d["box"], g) >= 0.3 for g in gts)
                and 0.021 <= (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])/(W*H) <= 0.38]
        c_sc.sort(key=lambda d: -d["score"])
        box = [int(x) for x in c_sc[0]["box"]] if c_sc else [100, 100, 300, 300]
        title += f" ({c_sc[0]['score']:.3f})" if c_sc else ""
    x1, y1, x2, y2 = box
    # Full view with box + zoomed crop
    vis = img.copy()
    for g in r["boxes"]:
        gx1, gy1, gx2, gy2 = map(int, g["box"])
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 3)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 60, 60) if "NEG" in title or "GOOD" in title else (0, 220, 255), 4)
    crop = img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)].copy()
    S = 360
    t1 = cv2.resize(vis, (S, S))
    t2 = cv2.resize(crop, (S, S))
    cv2.putText(t1, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(t2, f"crop {x2-x1}x{y2-y1}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    tiles.append(np.hstack([t1, t2]))

grid = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])
cv2.imwrite(str(OUT), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
print("Saved", OUT)
