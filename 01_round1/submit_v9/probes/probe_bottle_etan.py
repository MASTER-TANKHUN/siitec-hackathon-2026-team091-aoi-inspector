"""Probe: Pixelwise tangential-excess edge physics e_tan = max(0, |g_t| - k * |g_r|)
across ALL 5 orientations of train and dev (excluding lab.HOLD) for ALL bottles!
Physics:
  On an intact top-down circular bottle, intensity contours are concentric circles,
  so gradient is strictly radial (|g_r| >> |g_t|), making max(0, |g_t| - |g_r|) = 0
  even under slight center shift / perspective eccentricity.
  Only radial cracks, notches, and broken glass fracture edges cut across concentric rings,
  producing pixels with |g_t| > |g_r| (strong tangential gradient dominating radial gradient).
"""
import sys, math
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
from mass_p10 import cands, TR, DEV, so, lab
from probe_tool import hooked, iou, auroc

PT = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
SRC = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")

ns = {"_DBG": []}
exec(compile(hooked(SRC), "probe", "exec"), ns)

def bottle_etan_maps(img, info):
    H, W = img.shape[:2]
    cx, cy, rad = info["cx"] * W, info["cy"] * H, info["rad"] * W
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_s = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)

    # Also multi-scale (sigma=2.0) for slightly softer fracture edges
    g_m = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gxm = cv2.Sobel(g_m, cv2.CV_32F, 1, 0, ksize=3)
    gym = cv2.Sobel(g_m, cv2.CV_32F, 0, 1, ksize=3)

    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    inv_r = 1.0 / np.maximum(rr, 1.0)
    ct, st = dx * inv_r, dy * inv_r

    # Ring mask: exclude center dark hole (<0.38 rad) and outer background (>0.96 rad)
    # Wait: check 0095 inner rim radius! Let's use 0.35..0.96
    rim_m = ((rr >= 0.35 * rad) & (rr <= 0.96 * rad)).astype(np.float32)

    g_tan = np.abs(-gx * st + gy * ct) * rim_m
    g_rad = np.abs(gx * ct + gy * st) * rim_m
    e1 = np.maximum(0.0, g_tan - 1.0 * g_rad)
    e12 = np.maximum(0.0, g_tan - 1.2 * g_rad)
    e15 = np.maximum(0.0, g_tan - 1.5 * g_rad)

    gtm = np.abs(-gxm * st + gym * ct) * rim_m
    grm = np.abs(gxm * ct + gym * st) * rim_m
    em1 = np.maximum(0.0, gtm - 1.0 * grm)
    em12 = np.maximum(0.0, gtm - 1.2 * grm)

    # Also check dark radial cut specifically (negative Laplacian along tangent, or local angular dark drop)
    # And bright specular fracture flecks (high L & high e1)
    return {"e1": e1, "e12": e12, "e15": e15, "em1": em1, "em12": em12, "g_tan": g_tan, "g_rad": g_rad, "rr_rel": rr / max(rad, 1.0)}

# Load all 5 orientations of train and dev!
TR5 = {"r0": TR}
for o in ("r90", "r180", "r270", "mirror"):
    TR5[o] = lab.bench(f"trainrot_{o}")

empty_rows = []
second_rows = []

for grp, bdict in [("tr", TR5), ("dv", DEV)]:
    for o, b in bdict.items():
        sname = f"{grp}_{o}"
        C = cands(b, PT)
        for i, (r, c) in enumerate(zip(b.records, C)):
            if r["category"] != "bottle":
                continue
            if grp == "dv" and i in lab.HOLD:
                continue
            img = so.read_rgb(Path(b.folder) / r["file"])
            H, W = img.shape[:2]
            ns["_DBG"].clear()
            out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in c])
            if not ns["_DBG"]:
                info = ns["_bottle_info"](img)
            else:
                info, scored, part = ns["_DBG"][-1]

            maps = bottle_etan_maps(img, info)
            gts_s = [g["box"] for g in r["boxes"] if g["label"] == "bottle_broken_small"]
            gt_lbls = "/".join(sorted({g["label"][7:] for g in r["boxes"]})) or "good"

            if len(out) == 0:
                # Check all broken_small candidates
                for d in c:
                    if d["label"] != "bottle_broken_small" or d["score"] < 0.035:
                        continue
                    bx = d["box"]
                    sz = (bx[2]-bx[0])*(bx[3]-bx[1])/(W*H)
                    if not (0.0005 <= sz <= 0.28):
                        continue
                    x1, y1, x2, y2 = max(0, int(bx[0])), max(0, int(bx[1])), min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    e1 = maps["e1"][y1:y2, x1:x2]
                    e12 = maps["e12"][y1:y2, x1:x2]
                    e15 = maps["e15"][y1:y2, x1:x2]
                    em1 = maps["em1"][y1:y2, x1:x2]
                    em12 = maps["em12"][y1:y2, x1:x2]
                    gt = maps["g_tan"][y1:y2, x1:x2]
                    gr = maps["g_rad"][y1:y2, x1:x2]
                    pos = any(iou(bx, g) >= 0.3 for g in gts_s)
                    empty_rows.append(dict(
                        grp=grp, s=sname, f=r["file"][-8:-4], gt=gt_lbls, pos=pos,
                        raw=d["score"], sz=sz, img_sc=info["img_score"],
                        e1_n60=int((e1 >= 60).sum()),
                        e12_n60=int((e12 >= 60).sum()),
                        e15_n50=int((e15 >= 50).sum()),
                        e1_sum=float(e1[e1 >= 50].sum()) / 1000.0,
                        e12_sum=float(e12[e12 >= 50].sum()) / 1000.0,
                        em1_n40=int((em1 >= 40).sum()),
                        em12_n40=int((em12 >= 40).sum()),
                        em1_sum=float(em1[em1 >= 35].sum()) / 1000.0,
                        gt_ratio=float(np.percentile(gt, 99) / (np.percentile(gr, 95) + 1.0)),
                    ))
            else:
                out_bs = [o_d for o_d in out if o_d["label"] == "bottle_broken_small"]
                if out_bs:
                    unmatched_gts = [g for g in gts_s if not any(iou(o_d["box"], g) >= 0.3 for o_d in out_bs)]
                    for d in c:
                        if d["label"] != "bottle_broken_small" or d["score"] < 0.025:
                            continue
                        bx = d["box"]
                        if any(iou(bx, o_d["box"]) >= 0.15 or ns["_contain_frac"](bx, o_d["box"]) >= 0.5 or ns["_contain_frac"](o_d["box"], bx) >= 0.5 for o_d in out_bs):
                            continue
                        sz = (bx[2]-bx[0])*(bx[3]-bx[1])/(W*H)
                        if not (0.0005 <= sz <= 0.28):
                            continue
                        x1, y1, x2, y2 = max(0, int(bx[0])), max(0, int(bx[1])), min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        e1 = maps["e1"][y1:y2, x1:x2]
                        e12 = maps["e12"][y1:y2, x1:x2]
                        em1 = maps["em1"][y1:y2, x1:x2]
                        gt = maps["g_tan"][y1:y2, x1:x2]
                        gr = maps["g_rad"][y1:y2, x1:x2]
                        pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
                        second_rows.append(dict(
                            grp=grp, s=sname, f=r["file"][-8:-4], gt=gt_lbls, pos=pos,
                            raw=d["score"], sz=sz,
                            e1_98=float(np.percentile(e1, 98)),
                            e1_mean=float(e1.mean()),
                            e1_frac30=float((e1 >= 30).mean()),
                            e12_98=float(np.percentile(e12, 98)),
                            e12_frac25=float((e12 >= 25).mean()),
                            em1_98=float(np.percentile(em1, 98)),
                            em1_frac20=float((em1 >= 20).mean()),
                            gt_gr=float(np.percentile(gt, 98) / (np.percentile(gr, 95) + 1.0)),
                        ))

print("=== PART 1: EMPTY-OUTPUT BOTTLES across ALL 5 orients (train5 + dev5) ===")
print(f"Total: {len(empty_rows)}, POS: {sum(x['pos'] for x in empty_rows)}, NEG: {sum(not x['pos'] for x in empty_rows)}")
for k in ("raw", "e1_n60", "e12_n60", "e15_n50", "e1_sum", "e12_sum", "em1_n40", "em12_n40", "em1_sum", "gt_ratio"):
    P = [x[k] for x in empty_rows if x["pos"]]
    N = [x[k] for x in empty_rows if not x["pos"]]
    print(f"  {k:9s} AUROC={auroc(P, N):.4f}  POS min/med/max={min(P):.2f}/{np.median(P):.2f}/{max(P):.2f}  NEG p99/max={np.percentile(N, 99):.2f}/{max(N):.2f}")

print("\nALL POS in empty_rows:")
for x in sorted([x for x in empty_rows if x["pos"]], key=lambda z: (z["s"], z["f"], -z["em1_sum"])):
    print("  POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})

print("\nTOP 15 NEG in empty_rows by em1_sum:")
for x in sorted([x for x in empty_rows if not x["pos"]], key=lambda z: -z["em1_sum"])[:15]:
    print("  NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})

print("\nTOP 15 NEG in empty_rows by e12_sum:")
for x in sorted([x for x in empty_rows if not x["pos"]], key=lambda z: -z["e12_sum"])[:15]:
    print("  NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})

print("\n=== PART 2: SECOND-CHIP BOTTLES across ALL 5 orients (train5 + dev5) ===")
print(f"Total: {len(second_rows)}, POS: {sum(x['pos'] for x in second_rows)}, NEG: {sum(not x['pos'] for x in second_rows)}")
for k in ("raw", "sz", "e1_98", "e1_mean", "e1_frac30", "e12_98", "e12_frac25", "em1_98", "em1_frac20", "gt_gr"):
    P = [x[k] for x in second_rows if x["pos"]]
    N = [x[k] for x in second_rows if not x["pos"]]
    print(f"  {k:10s} AUROC={auroc(P, N):.4f}  POS min/med/max={min(P):.3f}/{np.median(P):.3f}/{max(P):.3f}  NEG p98/max={np.percentile(N, 98):.3f}/{max(N):.3f}")

print("\nALL POS in second_rows:")
for x in sorted([x for x in second_rows if x["pos"]], key=lambda z: (z["s"], z["f"])):
    print("  POS", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})

print("\nTOP 15 NEG in second_rows by e1_frac30 (with sz <= 0.005):")
for x in sorted([x for x in second_rows if not x["pos"] and x["sz"] <= 0.005], key=lambda z: -z["e1_frac30"])[:15]:
    print("  NEG", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})

print("\nTOP 15 NEG in second_rows by em1_frac20 (all sz):")
for x in sorted([x for x in second_rows if not x["pos"]], key=lambda z: -z["em1_frac20"])[:15]:
    print("  NEG", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != "grp"})
