import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
from mass_p10 import cands, TR, so

PT_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")
SC_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py")
OUT_DIR = Path(r"D:\_siit_hack2026\round1_work\submit_v9\figs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

pt = PT_PATH.read_text(encoding="utf-8-sig")
fn = so.load_code(SC_PATH.read_text(encoding="utf-8"), "my_filter")
C = cands(TR, pt)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = w * h
    return I / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I + 1e-9)

targets = {
    "0095": "bottle_broken_small",
    "0148": "bottle_broken_small",
    "0140": "metal_nut_scratch",
    "0171": "metal_nut_bent",
}

for r, c in zip(TR.records, C):
    k = r["file"][6:10]
    if k not in targets:
        continue
    tgt_lbl = targets[k]
    img = so.read_rgb(Path(TR.folder) / r["file"])
    H, W = img.shape[:2]
    out = fn(img, [dict(d, box=list(d["box"])) for d in c])
    f_hit, a_hit = so.match(out, r["boxes"])

    # Panel 1: Full image with GT, OUT, and matching OWLv2 candidates
    p1 = img.copy()
    same = sorted([d for d in c if d["label"] == tgt_lbl], key=lambda d: -d["score"])
    print(f"\n=== train_{k} ({r['category']}) target={tgt_lbl} ===")
    print("  GTs:", [(g["label"], [int(x) for x in g["box"]], "HIT" if h else "MISS") for g, h in zip(r["boxes"], a_hit)])
    print("  OUT:", [(d["label"], round(d["score"], 4), [int(x) for x in d["box"]], "TP" if h else "FP") for d, h in zip(out, f_hit)])
    print(f"  All {tgt_lbl} candidates ({len(same)}):")
    missed_gts = [g for g, h in zip(r["boxes"], a_hit) if not h]
    for rank, d in enumerate(same, 1):
        miou = max((iou(d["box"], g["box"]) for g in missed_gts), default=0.0)
        sz = (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])/(W*H)
        print(f"    #{rank:2d} sc={d['score']:.4f} iou_miss={miou:.3f} sz={sz:.4f} box={[int(x) for x in d['box']]}")
        if miou >= 0.3 or rank <= 3:
            x1, y1, x2, y2 = map(int, d["box"])
            col = (0, 220, 255) if miou >= 0.3 else (220, 120, 255)
            cv2.rectangle(p1, (x1, y1), (x2, y2), col, 3)
            cv2.putText(p1, f"#{rank} {d['score']:.3f}", (x1 + 3, max(20, y1 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

    for g, h in zip(r["boxes"], a_hit):
        x1, y1, x2, y2 = map(int, g["box"])
        col = (60, 255, 60) if h else (255, 40, 40)
        cv2.rectangle(p1, (x1, y1), (x2, y2), col, 4)
        cv2.putText(p1, ("GT-HIT" if h else "GT-MISS"), (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)

    for d in out:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(p1, (x1, y1), (x2, y2), (255, 165, 0), 3)

    # Panel 2: Zoom around missed GT (clean)
    g = missed_gts[0]
    gx1, gy1, gx2, gy2 = map(int, g["box"])
    bw, bh = gx2 - gx1, gy2 - gy1
    pad = max(60, int(0.8 * max(bw, bh)))
    cx1, cy1 = max(0, gx1 - pad), max(0, gy1 - pad)
    cx2, cy2 = min(W, gx2 + pad), min(H, gy2 + pad)
    crop_clean = img[cy1:cy2, cx1:cx2].copy()
    crop_annot = crop_clean.copy()
    cv2.rectangle(crop_annot, (gx1 - cx1, gy1 - cy1), (gx2 - cx1, gy2 - cy1), (255, 40, 40), 2)
    for rank, d in enumerate(same, 1):
        if iou(d["box"], g["box"]) >= 0.3:
            bx1, by1, bx2, by2 = map(int, d["box"])
            cv2.rectangle(crop_annot, (bx1 - cx1, by1 - cy1), (bx2 - cx1, by2 - cy1), (0, 220, 255), 2)

    S = 540
    t1 = cv2.resize(p1, (S, S))
    t2 = cv2.resize(crop_clean, (S, S), interpolation=cv2.INTER_NEAREST if (cx2-cx1) < 200 else cv2.INTER_LINEAR)
    t3 = cv2.resize(crop_annot, (S, S), interpolation=cv2.INTER_NEAREST if (cx2-cx1) < 200 else cv2.INTER_LINEAR)
    cv2.putText(t1, f"train_{k} full (red=FN cyan=cand)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(t2, f"zoom clean ({bw}x{bh}px)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(t3, "zoom + GT(red) + cand(cyan)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    vis = np.hstack([t1, t2, t3])
    out_p = OUT_DIR / f"fn_{k}_{tgt_lbl}.png"
    cv2.imwrite(str(out_p), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"  Saved {out_p}")
