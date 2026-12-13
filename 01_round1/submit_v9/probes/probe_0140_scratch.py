"""Probe: Inspect metal_nut_scratch candidates across train and dev0 (especially train_0140 #8)
Hypothesis:
  1. When a nut has multiple scratches (2-3 flanges damaged), 4-fold median in _nut_info can be
     contaminated or fail for pale/bright fine scratches (which increase high-freq linear texture
     rather than smooth bare steel warmth).
  2. Test rotation-invariant full-res linear scratch physics (bright/dark Frangi ridges, directional
     structure tensor coherence, 4-fold max-reference symmetry comparing against cleanest symmetric
     quadrant, local gradient anisotropy) across ALL nut images (both empty/single/multi-scratch).
"""
import sys, math
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
from mass_p10 import cands, TR, DEV, so, lab
from probe_tool import hooked, iou, crop_map, auroc

PT = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
SRC = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")

ns = {"_DBG": []}
exec(compile(hooked(SRC), "probe", "exec"), ns)

def compute_scratch_fullres(img, info):
    """Rotation-invariant full-res scratch physics on metal_nut."""
    H, W = img.shape[:2]
    # Eroded nut mask at full res (exclude outer rim bevel & inner hole edge)
    m_small = info["mask"].astype(np.uint8) # note: info["mask"] is dilated! Recompute exact part mask!
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    m_exact = ns["_part_mask"](small, bright_bg=False)
    m_f = cv2.resize(m_exact, (W, H), interpolation=cv2.INTER_NEAREST)
    er_f = cv2.erode(m_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab_f = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1. Fine linear ridge response (bright & dark scratches via Hessian / tophat / blackhat)
    # Multi-scale bright ridge (Frangi with -gray) and dark ridge (Frangi with +gray) at half-res (350px) for speed
    S = 350
    g_h = cv2.resize(gray, (S, S), interpolation=cv2.INTER_AREA)
    er_h = cv2.resize(er_f, (S, S), interpolation=cv2.INTER_NEAREST)
    er_h_u8 = (er_h > 0.5).astype(np.uint8)

    # Bright ridge (e.g. pale scuff/scratch streaks) and dark ridge
    fr_dark = ns["_frangi_dark_valley"](g_h, er_h_u8)
    fr_bright = ns["_frangi_dark_valley"](255.0 - g_h, er_h_u8)

    # 2. 4-fold rotational comparison at S=350 on (a) luminance, (b) Lab a*, (c) gradient, (d) bright-ridge
    cx_h, cy_h = info["cx"] * S, info["cy"] * S
    a_h = cv2.resize(lab_f[:, :, 1], (S, S), interpolation=cv2.INTER_AREA)
    L_h = cv2.resize(lab_f[:, :, 0], (S, S), interpolation=cv2.INTER_AREA)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Tophat & blackhat at half-res
    th_h = cv2.morphologyEx(g_h, cv2.MORPH_TOPHAT, k7) * er_h
    bh_h = cv2.morphologyEx(g_h, cv2.MORPH_BLACKHAT, k7) * er_h

    # Compare each pixel against the 3 rotated copies (90, 180, 270)
    # Using min/max/median with small spatial tolerance (3x3)
    k3 = np.ones((3, 3), np.uint8)
    r_fb, r_L, r_a, r_th = [], [], [], []
    for ang in (90.0, 180.0, 270.0):
        Rm = cv2.getRotationMatrix2D((cx_h, cy_h), ang, 1.0)
        r_fb.append(cv2.warpAffine(fr_bright, Rm, (S, S), borderMode=cv2.BORDER_REPLICATE))
        r_L.append(cv2.warpAffine(L_h, Rm, (S, S), borderMode=cv2.BORDER_REPLICATE))
        r_a.append(cv2.warpAffine(a_h, Rm, (S, S), borderMode=cv2.BORDER_REPLICATE))
        r_th.append(cv2.warpAffine(th_h, Rm, (S, S), borderMode=cv2.BORDER_REPLICATE))

    # Bright scratch excess over cleanest rotated copy (min across 3 rotated copies) vs median across 3 rotated copies
    fb_med = np.median(np.stack(r_fb, axis=0), axis=0)
    fb_min = np.min(np.stack(r_fb, axis=0), axis=0)
    fb_ex_med = np.maximum(0.0, fr_bright - cv2.dilate(fb_med, k3)) * er_h
    fb_ex_min = np.maximum(0.0, fr_bright - cv2.dilate(fb_min, k3)) * er_h

    # Lab a* excess over cleanest (min) rotated copy (handles when 2-3 quadrants are scratched!)
    a_min = np.min(np.stack(r_a, axis=0), axis=0)
    a_ex_min = np.maximum(0.0, a_h - cv2.dilate(a_min, k3)) * er_h

    # Tophat excess over rotated median
    th_med = np.median(np.stack(r_th, axis=0), axis=0)
    th_ex = np.maximum(0.0, th_h - cv2.dilate(th_med, k3)) * er_h

    # Local high-pass texture / Sobel orientation coherence inside box will be computed per box
    return {
        "S": S,
        "g_h": g_h,
        "er_h": er_h,
        "fr_dark": fr_dark,
        "fr_bright": fr_bright,
        "fb_ex_med": fb_ex_med,
        "fb_ex_min": fb_ex_min,
        "a_ex_min": a_ex_min,
        "th_ex": th_ex,
        "th_h": th_h,
        "bh_h": bh_h,
    }

rows_multi = []  # Unselected candidates on nuts that ALREADY have >=1 scratch output (like 0140#8!)
rows_all = []    # Unselected candidates across ALL nuts (including good nuts, bent, color)

for sname, b in [("train", TR), ("dev0", DEV["r0"])]:
    C = cands(b, PT)
    for i, (r, c) in enumerate(zip(b.records, C)):
        if r["category"] != "metal_nut":
            continue
        if sname != "train" and i in lab.HOLD:
            continue
        img = so.read_rgb(Path(b.folder) / r["file"])
        H, W = img.shape[:2]
        ns["_DBG"].clear()
        out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in c])
        if not ns["_DBG"]:
            continue
        info, scored, part = ns["_DBG"][-1]
        if info["flip_score"] >= ns["FLIP_DOF_MIDPOINT"]:
            continue

        out_sc = [o for o in out if o["label"] == "metal_nut_scratch"]
        gts_sc = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
        unmatched_gts = [g for g in gts_sc if not any(iou(o["box"], g) >= 0.3 for o in out_sc)]
        gt_lbls = "/".join(sorted({g["label"][10:] for g in r["boxes"]})) or "good"

        maps = compute_scratch_fullres(img, info)
        S = maps["S"]

        for d in scored:
            if d["label"] != "metal_nut_scratch":
                continue
            # Only look at candidates NOT already output (below threshold or dropped)
            if any(iou(d["box"], o["box"]) >= 0.3 for o in out_sc):
                continue
            bx = d["box"]
            sz = d["_sz"]
            if d.get("orig_sc", d["score"]) < 0.030:
                continue
            # Also exclude if overlapping another output class strongly
            if any(iou(bx, o["box"]) >= 0.3 for o in out):
                continue
            ax1 = max(0, min(S - 1, int(bx[0] / W * S)))
            ay1 = max(0, min(S - 1, int(bx[1] / H * S)))
            ax2 = max(ax1 + 1, min(S, int(math.ceil(bx[2] / W * S))))
            ay2 = max(ay1 + 1, min(S, int(math.ceil(bx[3] / H * S))))

            er_p = maps["er_h"][ay1:ay2, ax1:ax2]
            if er_p.sum() < 20:
                continue
            m_in = er_p > 0.5
            # Compute features
            fb_p = maps["fr_bright"][ay1:ay2, ax1:ax2][m_in]
            fd_p = maps["fr_dark"][ay1:ay2, ax1:ax2][m_in]
            fbm_p = maps["fb_ex_med"][ay1:ay2, ax1:ax2][m_in]
            fbn_p = maps["fb_ex_min"][ay1:ay2, ax1:ax2][m_in]
            am_p = maps["a_ex_min"][ay1:ay2, ax1:ax2][m_in]
            the_p = maps["th_ex"][ay1:ay2, ax1:ax2][m_in]

            # Structure tensor coherence on masked interior gradients
            gp = maps["g_h"][ay1:ay2, ax1:ax2]
            gx = cv2.Sobel(gp, cv2.CV_32F, 1, 0, ksize=3)[m_in]
            gy = cv2.Sobel(gp, cv2.CV_32F, 0, 1, ksize=3)[m_in]
            jxx, jyy, jxy = float((gx*gx).mean()), float((gy*gy).mean()), float((gx*gy).mean())
            coh = math.sqrt((jxx - jyy)**2 + 4*jxy*jxy) / (jxx + jyy + 1e-4)

            # Standard v8 features inside box
            cs_p, _ = crop_map(info["coat_strip"], bx, W, H)
            ns_p, _ = crop_map(info["nospec_coat"], bx, W, H)
            bh_p, _ = crop_map(info["bevel_hat"], bx, W, H)
            amap_p, _ = crop_map(info["amap"], bx, W, H)

            pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
            rec = dict(
                set=sname, f=r["file"][-8:-4], gt=gt_lbls, n_out=len(out_sc), pos=pos,
                raw=d.get("orig_sc", d["score"]), sc=d["score"], sz=sz,
                c95=float(np.percentile(cs_p, 95)), nsc95=float(np.percentile(ns_p, 95)),
                h99=float(np.percentile(bh_p, 99)), am98=float(np.percentile(amap_p, 98)),
                fb98=float(np.percentile(fb_p, 98)), fd98=float(np.percentile(fd_p, 98)),
                fbm98=float(np.percentile(fbm_p, 98)), fbn98=float(np.percentile(fbn_p, 98)),
                amin95=float(np.percentile(am_p, 95)), the98=float(np.percentile(the_p, 98)),
                coh=coh,
            )
            rows_all.append(rec)
            if len(out_sc) >= 1:
                rows_multi.append(rec)

for title, rows in [("MULTI-SCRATCH NUTS (already >=1 scratch kept)", rows_multi), ("ALL NUTS (unkept scratch cands)", rows_all)]:
    print(f"\n=== {title} (total={len(rows)}, POS={sum(x['pos'] for x in rows)}, NEG={sum(not x['pos'] for x in rows)}) ===")
    keys = ("raw", "sz", "c95", "nsc95", "h99", "am98", "fb98", "fd98", "fbm98", "fbn98", "amin95", "the98", "coh")
    for k in keys:
        P = [x[k] for x in rows if x["pos"]]
        N = [x[k] for x in rows if not x["pos"]]
        print(f"  {k:7s} AUROC={auroc(P, N):.3f}  POS min/max={min(P) if P else 0:.3f}/{max(P) if P else 0:.3f}  NEG p95/max={np.percentile(N, 95) if N else 0:.3f}/{max(N) if N else 0:.3f}")
    print("  ALL POS:")
    for x in rows:
        if x["pos"]:
            print("   POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
    if rows is rows_multi:
        print("  TOP 15 NEG in multi-scratch by fbm98:")
        for x in sorted([x for x in rows if not x["pos"]], key=lambda z: -z["fbm98"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
        print("  TOP 15 NEG in multi-scratch by amin95:")
        for x in sorted([x for x in rows if not x["pos"]], key=lambda z: -z["amin95"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
