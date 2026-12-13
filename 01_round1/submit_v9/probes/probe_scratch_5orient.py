"""Probe: Asymmetric Directional Linear Scratch Physics across ALL 5 orientations of train5 & dev5 (excl. HOLD).
Physics:
  A normal metal nut has 4-fold rotational symmetry (including all straight flange bevels and concentric
  machining grooves). A scratch is an ASYMMETRIC linear streak (either dark gouge or bright/pale parallel
  scuff) that breaks 4-fold symmetry AND has strong directional coherence (parallel edges) in the
  asymmetric residual!
  We test BOTH:
    - Multi-scratch nuts (already >=1 scratch passed, like train_0140#3)
    - Empty/missed scratch nuts (0 scratch passed, e.g. dev5 missed scratches)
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

def nut_asym_linear_maps(img, info):
    """Compute 4-fold asymmetric high-pass residual and gradient structure maps at 350x350."""
    H, W = img.shape[:2]
    S = 350
    small = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    m_exact = ns["_part_mask"](small, bright_bg=False)
    er = cv2.erode(m_exact, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(np.float32)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # High-pass to remove slow lighting variation across the nut
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 9.0)

    # Also compute Sobel gradients
    g_s = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    cx, cy = info["cx"] * S, info["cy"] * S
    # Find best small rotation alignment per 90-deg multiple using mask/gray, like _nut_info
    # Fast: compute rotated copies of hp and gmag at (90, 180, 270) with 5x5 morph tolerance
    k5 = np.ones((5, 5), np.uint8)
    hp_diffs = []
    hp_pos_diffs = []
    gm_diffs = []
    for ang in (90.0, 180.0, 270.0):
        # Fine angle alignment (-2, 0, +2) on gray to handle slight center/angle offset
        best_d, best_dm = None, 1e9
        best_rm = None
        for da in (-2.0, 0.0, 2.0):
            Rm = cv2.getRotationMatrix2D((cx, cy), ang + da, 1.0)
            rot_g = cv2.warpAffine(g_s, Rm, (S, S), borderMode=cv2.BORDER_REPLICATE)
            dm = float(np.abs(g_s - rot_g)[er > 0.5].mean()) if er.sum() > 50 else 0.0
            if dm < best_dm:
                best_dm, best_rm = dm, Rm
        rot_hp = cv2.warpAffine(hp, best_rm, (S, S), borderMode=cv2.BORDER_REPLICATE)
        rot_gm = cv2.warpAffine(gmag, best_rm, (S, S), borderMode=cv2.BORDER_REPLICATE)
        d_hp = np.maximum(hp - cv2.dilate(rot_hp, k5), 0.0) + np.maximum(cv2.erode(rot_hp, k5) - hp, 0.0)
        d_pos = np.maximum(hp - cv2.dilate(rot_hp, k5), 0.0)
        d_gm = np.maximum(gmag - cv2.dilate(rot_gm, k5), 0.0)
        hp_diffs.append(d_hp)
        hp_pos_diffs.append(d_pos)
        gm_diffs.append(d_gm)

    # Minimum across 3 rotations = strictly asymmetric vs ALL 3 other quadrants!
    # Also median across 3 rotations = asymmetric vs at least 2 of 3 other quadrants (handles 2-3 scratched flanges!)
    hp_asym_min = np.min(hp_diffs, axis=0) * er
    hp_asym_med = np.median(hp_diffs, axis=0) * er
    hp_pos_min = np.min(hp_pos_diffs, axis=0) * er
    gm_asym_min = np.min(gm_diffs, axis=0) * er
    gm_asym_med = np.median(gm_diffs, axis=0) * er

    # Tangential vs radial gradient on the nut (machining marks are concentric -> radial gradient!)
    yy, xx = np.mgrid[:S, :S].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy) + 1e-6
    ct, st = dx / rr, dy / rr
    g_tan = np.abs(-gx * st + gy * ct) * er
    g_rad = np.abs(gx * ct + gy * st) * er

    return {
        "S": S, "er": er, "gx": gx, "gy": gy, "gmag": gmag,
        "hp_asym_min": hp_asym_min, "hp_asym_med": hp_asym_med,
        "hp_pos_min": hp_pos_min, "gm_asym_min": gm_asym_min, "gm_asym_med": gm_asym_med,
        "g_tan": g_tan, "g_rad": g_rad,
    }

TR5 = {"r0": TR}
for o in ("r90", "r180", "r270", "mirror"):
    TR5[o] = lab.bench(f"trainrot_{o}")

multi_rows = []
empty_rows = []

for grp, bdict in [("tr", TR5), ("dv", DEV)]:
    for o, b in bdict.items():
        sname = f"{grp}_{o}"
        C = cands(b, PT)
        for i, (r, c) in enumerate(zip(b.records, C)):
            if r["category"] != "metal_nut" or (grp == "dv" and i in lab.HOLD):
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

            out_sc = [o_d for o_d in out if o_d["label"] == "metal_nut_scratch"]
            gts_sc = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
            unmatched_gts = [g for g in gts_sc if not any(iou(o_d["box"], g) >= 0.3 for o_d in out_sc)]
            gt_lbls = "/".join(sorted({g["label"][10:] for g in r["boxes"]})) or "good"

            # Only compute maps if nut has >=1 scratch output OR no output at all
            if not (len(out_sc) >= 1 or len(out) == 0):
                continue

            maps = nut_asym_linear_maps(img, info)
            S = maps["S"]

            for d in scored:
                if d["label"] != "metal_nut_scratch":
                    continue
                bx = d["box"]
                if any(iou(bx, o_d["box"]) >= 0.3 for o_d in out):
                    continue
                raw = d.get("orig_sc", d["score"])
                if raw < 0.030:
                    continue
                sz = d["_sz"]
                if not (0.021 <= sz <= 0.38):
                    continue
                ax1 = max(0, min(S - 1, int(bx[0] / W * S)))
                ay1 = max(0, min(S - 1, int(bx[1] / H * S)))
                ax2 = max(ax1 + 1, min(S, int(math.ceil(bx[2] / W * S))))
                ay2 = max(ay1 + 1, min(S, int(math.ceil(bx[3] / H * S))))
                er_p = maps["er"][ay1:ay2, ax1:ax2]
                m_in = er_p > 0.5
                if m_in.sum() < 30:
                    continue

                # Structure tensor coherence on all interior gradients
                gx = maps["gx"][ay1:ay2, ax1:ax2][m_in]
                gy = maps["gy"][ay1:ay2, ax1:ax2][m_in]
                jxx, jyy, jxy = float((gx*gx).mean()), float((gy*gy).mean()), float((gx*gy).mean())
                coh = math.sqrt((jxx - jyy)**2 + 4*jxy*jxy) / (jxx + jyy + 1e-4)

                # Weighted structure tensor coherence weighted by ASYMMETRIC residual (hp_asym_med)!
                w_asym = maps["hp_asym_med"][ay1:ay2, ax1:ax2][m_in]
                w_sum = float(w_asym.sum()) + 1e-4
                wjxx = float((w_asym * gx * gx).sum()) / w_sum
                wjyy = float((w_asym * gy * gy).sum()) / w_sum
                wjxy = float((w_asym * gx * gy).sum()) / w_sum
                wcoh = math.sqrt((wjxx - wjyy)**2 + 4*wjxy*wjxy) / (wjxx + wjyy + 1e-4)

                # Also angle alignment with already-detected scratches (if multi-scratch!)
                angle_align = 0.0
                if len(out_sc) >= 1:
                    # Principal edge orientation of this box
                    theta_c = 0.5 * math.atan2(2 * jxy, jxx - jyy)
                    aligns = []
                    for o_d in out_sc:
                        ob = o_d["box"]
                        ox1, oy1 = max(0, int(ob[0]/W*S)), max(0, int(ob[1]/H*S))
                        ox2, oy2 = min(S, int(math.ceil(ob[2]/W*S))), min(S, int(math.ceil(ob[3]/H*S)))
                        om = maps["er"][oy1:oy2, ox1:ox2] > 0.5
                        if om.sum() >= 30:
                            ogx = maps["gx"][oy1:oy2, ox1:ox2][om]
                            ogy = maps["gy"][oy1:oy2, ox1:ox2][om]
                            ojxx, ojyy, ojxy = float((ogx*ogx).mean()), float((ogy*ogy).mean()), float((ogx*ogy).mean())
                            theta_o = 0.5 * math.atan2(2 * ojxy, ojxx - ojyy)
                            aligns.append(abs(math.cos(theta_c - theta_o)))
                    angle_align = max(aligns) if aligns else 0.0

                hp_min_p = maps["hp_asym_min"][ay1:ay2, ax1:ax2][m_in]
                hp_med_p = maps["hp_asym_med"][ay1:ay2, ax1:ax2][m_in]
                gm_min_p = maps["gm_asym_min"][ay1:ay2, ax1:ax2][m_in]
                gm_med_p = maps["gm_asym_med"][ay1:ay2, ax1:ax2][m_in]
                amap_p, _ = crop_map(info["amap"], bx, W, H)
                bh_p, _ = crop_map(info["bevel_hat"], bx, W, H)
                cs_p, _ = crop_map(info["coat_strip"], bx, W, H)
                ns_p, _ = crop_map(info["nospec_coat"], bx, W, H)

                pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
                rec = dict(
                    s=sname, f=r["file"][-8:-4], gt=gt_lbls, n_out=len(out_sc), pos=pos,
                    raw=raw, sc=d["score"], sz=sz,
                    coh=coh, wcoh=wcoh, align=angle_align,
                    am98=float(np.percentile(amap_p, 98)),
                    h99=float(np.percentile(bh_p, 99)),
                    c95=float(np.percentile(cs_p, 95)),
                    nsc95=float(np.percentile(ns_p, 95)),
                    hmin95=float(np.percentile(hp_min_p, 95)),
                    hmed95=float(np.percentile(hp_med_p, 95)),
                    hmed_mean=float(hp_med_p.mean()),
                    gmin95=float(np.percentile(gm_min_p, 95)),
                    gmed95=float(np.percentile(gm_med_p, 95)),
                    gmed_mean=float(gm_med_p.mean()),
                )
                if len(out_sc) >= 1:
                    multi_rows.append(rec)
                else:
                    empty_rows.append(rec)

for title, rows in [("MULTI-SCRATCH NUTS (5 orients tr5+dv5)", multi_rows), ("EMPTY NUTS (5 orients tr5+dv5)", empty_rows)]:
    print(f"\n=== {title} (total={len(rows)}, POS={sum(x['pos'] for x in rows)}, NEG={sum(not x['pos'] for x in rows)}) ===", flush=True)
    keys = ("raw", "coh", "wcoh", "align", "am98", "h99", "c95", "nsc95", "hmin95", "hmed95", "hmed_mean", "gmin95", "gmed95", "gmed_mean")
    for k in keys:
        P = [x[k] for x in rows if x["pos"]]
        N = [x[k] for x in rows if not x["pos"]]
        if P and N:
            print(f"  {k:9s} AUROC={auroc(P, N):.4f}  POS min/med/max={min(P):.3f}/{np.median(P):.3f}/{max(P):.3f}  NEG p95/max={np.percentile(N, 95):.3f}/{max(N):.3f}")
    print("  ALL POS:")
    for x in sorted([x for x in rows if x["pos"]], key=lambda z: (z["s"], z["f"])):
        print("   POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
    if rows is multi_rows:
        print("  TOP 15 NEG in multi_rows with coh>=0.48 sorted by hmed_mean:")
        cands_n = [x for x in rows if not x["pos"] and x["coh"] >= 0.48]
        for x in sorted(cands_n, key=lambda z: -z["hmed_mean"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
        print("  TOP 15 NEG in multi_rows with coh>=0.48 sorted by am98:")
        for x in sorted(cands_n, key=lambda z: -z["am98"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
