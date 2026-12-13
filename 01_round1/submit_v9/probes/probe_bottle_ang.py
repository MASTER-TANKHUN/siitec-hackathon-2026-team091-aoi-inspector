"""Probe: Full-resolution rotation-invariant local angular break physics for bottle_broken_small.
Tests hypothesis on ALL bottle images in train (r0) and dev (r0 + rotated, excluding lab.HOLD).
Specifically checks:
  1. Empty-output bottles (like train_0095) vs normal bottles and other bottle defects
  2. Tiny second-chip candidates (like train_0148#2) vs all small FP candidates on bottles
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

def compute_bottle_fullres_ang(img, info):
    """Rotation-invariant full-resolution local angular break maps.
    Uses polar coordinates centered on the bottle (or inner bore) with local angular reference
    and tiny radial tolerance (+/- 2px) so slight eccentricity / uneven lighting cancel out,
    while sharp localized radial cracks, nicks, and inner-rim chips stand out strongly.
    """
    H, W = img.shape[:2]
    cx, cy, rad = info["cx"] * W, info["cy"] * H, info["rad"] * W

    # Refine center using inner dark bore if clean, or keep outer center; compute both!
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab_img = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.8), cv2.COLOR_RGB2LAB).astype(np.float32)

    # Full-res polar unwrap: A=720 (0.5 deg/step), R=int(rad)
    A = 720
    R = max(64, int(round(rad)))
    pol_g = cv2.warpPolar(gray, (R, A), (cx, cy), rad, cv2.WARP_POLAR_LINEAR)
    pol_L = cv2.warpPolar(lab_img[:, :, 0], (R, A), (cx, cy), rad, cv2.WARP_POLAR_LINEAR)

    # Local angular comparison at +/- dA degrees with radial tolerance +/- dr pixels
    # Circularly pad along angle axis (axis=0)
    def local_ang_excess(pol, d_ang=12, r_tol=2):
        # Reference from +/- d_ang (e.g. +/- 6 deg) and +/- 2*d_ang
        pad_a = d_ang * 2
        p = np.pad(pol, ((pad_a, pad_a), (0, 0)), mode="wrap")
        # Take left and right neighbors along angle
        left1 = p[pad_a - d_ang : pad_a - d_ang + A]
        right1 = p[pad_a + d_ang : pad_a + d_ang + A]
        left2 = p[pad_a - 2*d_ang : pad_a - 2*d_ang + A]
        right2 = p[pad_a + 2*d_ang : pad_a + 2*d_ang + A]
        # Stack neighbors -> local min/max with radial tolerance
        ref_stack = np.stack([left1, right1, left2, right2], axis=0)
        ref_med = np.median(ref_stack, axis=0)
        k_rad = np.ones((1, 2 * r_tol + 1), np.uint8)
        ref_hi = cv2.dilate(np.max(ref_stack, axis=0), k_rad)
        ref_lo = cv2.erode(np.min(ref_stack, axis=0), k_rad)
        # Excess above/below local angular envelope
        ex_hi = np.maximum(0.0, pol - ref_hi)
        ex_lo = np.maximum(0.0, ref_lo - pol)
        # Also bilateral median excess with radial tolerance
        m_hi = cv2.dilate(ref_med, k_rad)
        m_lo = cv2.erode(ref_med, k_rad)
        ex_med = np.maximum(0.0, pol - m_hi) + np.maximum(0.0, m_lo - pol)
        return ex_hi, ex_lo, ex_med

    # Scale 1: narrow notches/cracks (d_ang=10 -> 5 deg, r_tol=2px)
    ex_hi_s, ex_lo_s, ex_med_s = local_ang_excess(pol_g, d_ang=10, r_tol=2)
    # Scale 2: wider chips like 0095 (d_ang=40 -> 20 deg, r_tol=4px)
    ex_hi_w, ex_lo_w, ex_med_w = local_ang_excess(pol_g, d_ang=45, r_tol=4)

    # Mask out very inner center (<0.35 rad) and outer background (>0.96 rad)
    r_frac = np.arange(R, dtype=np.float32)[None, :] / R
    rim_m = ((r_frac >= 0.35) & (r_frac <= 0.96)).astype(np.float32)

    # Also compute exact Cartesian tangential gradient |g_t| vs radial gradient |g_r|
    g_s = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy) + 1e-6
    ct, st = dx / rr, dy / rr
    g_tan = np.abs(-gx * st + gy * ct)
    g_rad = np.abs(gx * ct + gy * st)

    # Map polar excesses back to Cartesian
    def back(pm):
        c = cv2.warpPolar((pm * rim_m).astype(np.float32), (W, H), (cx, cy), rad, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
        return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)

    cart_s = back(ex_hi_s + ex_lo_s)
    cart_lo_s = back(ex_lo_s)
    cart_w = back(ex_hi_w + ex_lo_w)
    cart_med_w = back(ex_med_w)

    return {
        "cart_s": cart_s,
        "cart_lo_s": cart_lo_s,
        "cart_w": cart_w,
        "cart_med_w": cart_med_w,
        "g_tan": g_tan,
        "g_rad": g_rad,
        "rr_rel": rr / max(rad, 1.0),
    }

# Collect data across train r0 and dev r0 (first quick pass; if promising we test all 5 orients!)
empty_rows = []   # bottles where v8 outputs NOTHING (like 0095 and all good bottles)
second_rows = []  # bottles where v8 ALREADY outputs a bottle_broken_small (like 0148) -> remaining suppressed candidates

for sname, b in [("train", TR), ("dev0", DEV["r0"])]:
    C = cands(b, PT)
    for i, (r, c) in enumerate(zip(b.records, C)):
        if r["category"] != "bottle":
            continue
        if sname != "train" and i in lab.HOLD:
            continue
        img = so.read_rgb(Path(b.folder) / r["file"])
        H, W = img.shape[:2]
        ns["_DBG"].clear()
        out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in c])
        if not ns["_DBG"]:
            # Passed normal gate early return! Compute _bottle_info directly so we also inspect normal-gated bottles!
            info = ns["_bottle_info"](img)
        else:
            info, scored, part = ns["_DBG"][-1]

        maps = compute_bottle_fullres_ang(img, info)
        gts_s = [g["box"] for g in r["boxes"] if g["label"] == "bottle_broken_small"]
        gt_lbls = "/".join(sorted({g["label"][7:] for g in r["boxes"]})) or "good"

        if len(out) == 0:
            # Inspect all bottle_broken_small candidates with sz in SIZE_BOUNDS
            for d in c:
                if d["label"] != "bottle_broken_small":
                    continue
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                sz = (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])/(W*H)
                if not (0.0005 <= sz <= 0.28):
                    continue
                if d["score"] < 0.035:
                    continue
                cs = maps["cart_s"][y1:y2, x1:x2]
                cw = maps["cart_w"][y1:y2, x1:x2]
                cmw = maps["cart_med_w"][y1:y2, x1:x2]
                gt = maps["g_tan"][y1:y2, x1:x2]
                gr = maps["g_rad"][y1:y2, x1:x2]
                pos = any(iou(d["box"], g) >= 0.3 for g in gts_s)
                empty_rows.append(dict(
                    set=sname, f=r["file"][-8:-4], gt=gt_lbls, pos=pos,
                    raw=d["score"], sz=sz, img_sc=info["img_score"], rim_hot=info["rim_hot_px"],
                    s99=float(np.percentile(cs, 99)),
                    s_n30=int((cs >= 30).sum()),
                    w99=float(np.percentile(cw, 99)),
                    w995=float(np.percentile(cw, 99.5)),
                    w_n25=int((cw >= 25).sum()),
                    w_n40=int((cw >= 40).sum()),
                    mw99=float(np.percentile(cmw, 99)),
                    gt99=float(np.percentile(gt, 99)),
                    gt_n120=int((gt >= 120).sum()),
                    gt_ratio=float(np.percentile(gt, 99) / (np.percentile(gr, 95) + 1.0)),
                ))
        else:
            # Already has output(s) -> check if bottle_broken_small is already present
            out_bs = [o for o in out if o["label"] == "bottle_broken_small"]
            if out_bs:
                for d in c:
                    if d["label"] != "bottle_broken_small":
                        continue
                    # Skip candidates overlapping already-kept outputs
                    if any(iou(d["box"], o["box"]) >= 0.15 or ns["_contain_frac"](d["box"], o["box"]) >= 0.5 or ns["_contain_frac"](o["box"], d["box"]) >= 0.5 for o in out_bs):
                        continue
                    x1, y1, x2, y2 = [int(v) for v in d["box"]]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, x2), min(H, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    sz = (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])/(W*H)
                    if not (0.0005 <= sz <= 0.28):
                        continue
                    if d["score"] < 0.025:
                        continue
                    cs = maps["cart_s"][y1:y2, x1:x2]
                    clo = maps["cart_lo_s"][y1:y2, x1:x2]
                    gt = maps["g_tan"][y1:y2, x1:x2]
                    gr = maps["g_rad"][y1:y2, x1:x2]
                    # Unmatched GT only
                    unmatched_gts = [g for g in gts_s if not any(iou(o["box"], g) >= 0.3 for o in out_bs)]
                    pos = any(iou(d["box"], g) >= 0.3 for g in unmatched_gts)
                    cx_b = (d["box"][0]+d["box"][2])/(2*W)
                    cy_b = (d["box"][1]+d["box"][3])/(2*H)
                    rr_c = math.hypot(cx_b - info["cx"], cy_b - info["cy"]) / max(info["rad"], 1e-6)
                    second_rows.append(dict(
                        set=sname, f=r["file"][-8:-4], gt=gt_lbls, pos=pos,
                        raw=d["score"], sz=sz, rr=rr_c,
                        s98=float(np.percentile(cs, 98)),
                        s_max=float(cs.max()),
                        lo98=float(np.percentile(clo, 98)),
                        lo_max=float(clo.max()),
                        lo_mean=float(clo.mean()),
                        gt98=float(np.percentile(gt, 98)),
                        gt_max=float(gt.max()),
                        gt_gr=float(np.percentile(gt, 98) / (np.percentile(gr, 95) + 1.0)),
                    ))

print("=== PART 1: EMPTY-OUTPUT BOTTLES (0095 vs good/missed bottles) ===")
print(f"Total cands: {len(empty_rows)}, POS: {sum(x['pos'] for x in empty_rows)}, NEG: {sum(not x['pos'] for x in empty_rows)}")
for k in ("raw", "s99", "s_n30", "w99", "w995", "w_n25", "w_n40", "mw99", "gt99", "gt_n120", "gt_ratio"):
    P = [x[k] for x in empty_rows if x["pos"]]
    N = [x[k] for x in empty_rows if not x["pos"]]
    print(f"  {k:9s} AUROC={auroc(P, N):.3f}  POS min/max={min(P) if P else 0:.2f}/{max(P) if P else 0:.2f}  NEG p99/max={np.percentile(N, 99) if N else 0:.2f}/{max(N) if N else 0:.2f}")
print("\nALL POS in empty_rows:")
for x in empty_rows:
    if x["pos"]:
        print("  POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("\nTOP 12 NEG in empty_rows by w_n40:")
for x in sorted([x for x in empty_rows if not x["pos"]], key=lambda z: -z["w_n40"])[:12]:
    print("  NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("\nTOP 12 NEG in empty_rows by gt_n120:")
for x in sorted([x for x in empty_rows if not x["pos"]], key=lambda z: -z["gt_n120"])[:12]:
    print("  NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})

print("\n=== PART 2: SECOND-CHIP BOTTLES (0148#2 vs extra cands on broken_small bottles) ===")
print(f"Total cands: {len(second_rows)}, POS: {sum(x['pos'] for x in second_rows)}, NEG: {sum(not x['pos'] for x in second_rows)}")
for k in ("raw", "sz", "s98", "s_max", "lo98", "lo_max", "lo_mean", "gt98", "gt_max", "gt_gr"):
    P = [x[k] for x in second_rows if x["pos"]]
    N = [x[k] for x in second_rows if not x["pos"]]
    print(f"  {k:9s} AUROC={auroc(P, N):.3f}  POS min/max={min(P) if P else 0:.2f}/{max(P) if P else 0:.2f}  NEG p95/max={np.percentile(N, 95) if N else 0:.2f}/{max(N) if N else 0:.2f}")
print("\nALL POS in second_rows:")
for x in second_rows:
    if x["pos"]:
        print("  POS", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})
print("\nTOP 12 NEG in second_rows by lo98:")
for x in sorted([x for x in second_rows if not x["pos"]], key=lambda z: -z["lo98"])[:12]:
    print("  NEG", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})
print("\nTOP 12 NEG in second_rows by gt98:")
for x in sorted([x for x in second_rows if not x["pos"]], key=lambda z: -z["gt98"])[:12]:
    print("  NEG", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})
