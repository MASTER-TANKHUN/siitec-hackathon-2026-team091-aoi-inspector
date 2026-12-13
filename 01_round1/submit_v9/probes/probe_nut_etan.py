"""Probe: Polar Tangential-vs-Radial Scratch Physics on Metal Nuts (ALL 5 orientations of train5 & dev5, excl. HOLD).
Physics:
  Machined metal nuts have concentric circular lathe-turning grooves centered on (cx, cy).
  Every concentric groove has |g_r| >> |g_t|, so e_tan = max(0, |g_t| - k*|g_r|) cancels
  all circular turning grooves (unlike Cartesian coherence which is fooled by circular arcs!).
  Subtracting the 4-fold rotated copies (90/180/270 deg) of e_tan (and masking the eroded nut interior)
  further cancels the 4 symmetric straight flange edges, leaving ONLY asymmetric scratches cutting
  across the turning grooves!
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

def nut_etan_maps(img, info):
    H, W = img.shape[:2]
    # Work at full resolution (700x700) so fine scratches are crisp, just like bottle!
    cx, cy = info["cx"] * W, info["cy"] * H
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    m_small = ns["_part_mask"](small, bright_bg=False)
    m_f = cv2.resize(m_small, (W, H), interpolation=cv2.INTER_NEAREST)
    # Eroded interior (exclude outer flange rim & inner hole rim)
    k_er = max(15, int(min(H, W) * 0.032))
    er = cv2.erode(m_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))).astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_s = cv2.GaussianBlur(gray, (3, 3), 1.0)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)

    g_m = cv2.GaussianBlur(gray, (0, 0), 2.5)
    gxm = cv2.Sobel(g_m, cv2.CV_32F, 1, 0, ksize=3)
    gym = cv2.Sobel(g_m, cv2.CV_32F, 0, 1, ksize=3)

    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    inv_r = 1.0 / np.maximum(rr, 1.0)
    ct, st = dx * inv_r, dy * inv_r

    # Exclude center bore edge (rr < 0.20*W)
    ring_er = er * (rr >= 0.19 * min(H, W)).astype(np.float32)

    g_tan = np.abs(-gx * st + gy * ct) * ring_er
    g_rad = np.abs(gx * ct + gy * st) * ring_er
    e1 = np.maximum(0.0, g_tan - 1.0 * g_rad)
    e12 = np.maximum(0.0, g_tan - 1.2 * g_rad)

    gtm = np.abs(-gxm * st + gym * ct) * ring_er
    grm = np.abs(gxm * ct + gym * st) * ring_er
    em1 = np.maximum(0.0, gtm - 1.0 * grm)

    # Downsample e1, em1, g_tan, g_rad to S=256 for fast 4-fold symmetry subtraction!
    S = 256
    e1_s = cv2.resize(cv2.GaussianBlur(e1, (0, 0), 2.0), (S, S), interpolation=cv2.INTER_AREA)
    em1_s = cv2.resize(cv2.GaussianBlur(em1, (0, 0), 2.0), (S, S), interpolation=cv2.INTER_AREA)
    gt_s = cv2.resize(cv2.GaussianBlur(g_tan, (0, 0), 2.0), (S, S), interpolation=cv2.INTER_AREA)
    gr_s = cv2.resize(cv2.GaussianBlur(g_rad, (0, 0), 2.0), (S, S), interpolation=cv2.INTER_AREA)
    er_s = cv2.resize(ring_er, (S, S), interpolation=cv2.INTER_NEAREST)

    cx_s, cy_s = info["cx"] * S, info["cy"] * S
    k5 = np.ones((5, 5), np.uint8)
    r_e1, r_em1 = [], []
    for ang in (90.0, 180.0, 270.0):
        Rm = cv2.getRotationMatrix2D((cx_s, cy_s), ang, 1.0)
        re1 = cv2.warpAffine(e1_s, Rm, (S, S), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rem1 = cv2.warpAffine(em1_s, Rm, (S, S), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        r_e1.append(np.maximum(0.0, e1_s - cv2.dilate(re1, k5)))
        r_em1.append(np.maximum(0.0, em1_s - cv2.dilate(rem1, k5)))

    # min across 3 rotations (asymmetric vs all 3) and median (asymmetric vs >=2 of 3)
    ae1_min = np.min(r_e1, axis=0) * er_s
    ae1_med = np.median(r_e1, axis=0) * er_s
    aem1_min = np.min(r_em1, axis=0) * er_s
    aem1_med = np.median(r_em1, axis=0) * er_s

    # Signed tangential gradient for coherent linear direction (eliminating concentric arcs!)
    # Only keep gradient vector at pixels where |g_t| > |g_r|!
    tmask = (e1 > 20.0) & (ring_er > 0.5)

    return {
        "ring_er": ring_er, "e1": e1, "e12": e12, "em1": em1, "g_tan": g_tan, "g_rad": g_rad,
        "gx": gx, "gy": gy, "tmask": tmask,
        "S": S, "er_s": er_s, "ae1_min": ae1_min, "ae1_med": ae1_med,
        "aem1_min": aem1_min, "aem1_med": aem1_med, "gt_s": gt_s, "gr_s": gr_s,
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
            if not (len(out_sc) >= 1 or len(out) == 0):
                continue
            gts_sc = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
            unmatched_gts = [g for g in gts_sc if not any(iou(o_d["box"], g) >= 0.3 for o_d in out_sc)]
            gt_lbls = "/".join(sorted({g["label"][10:] for g in r["boxes"]})) or "good"

            maps = nut_etan_maps(img, info)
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
                x1, y1 = max(0, int(bx[0])), max(0, int(bx[1]))
                x2, y2 = min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                m_f = maps["ring_er"][y1:y2, x1:x2] > 0.5
                if m_f.sum() < 200:
                    continue

                e1_p = maps["e1"][y1:y2, x1:x2][m_f]
                e12_p = maps["e12"][y1:y2, x1:x2][m_f]
                em1_p = maps["em1"][y1:y2, x1:x2][m_f]
                gt_p = maps["g_tan"][y1:y2, x1:x2][m_f]
                gr_p = maps["g_rad"][y1:y2, x1:x2][m_f]

                # Coherence strictly on non-concentric pixels (|g_t| > |g_r|)!
                tm = maps["tmask"][y1:y2, x1:x2]
                if tm.sum() >= 30:
                    tgx = maps["gx"][y1:y2, x1:x2][tm]
                    tgy = maps["gy"][y1:y2, x1:x2][tm]
                    jxx, jyy, jxy = float((tgx*tgx).mean()), float((tgy*tgy).mean()), float((tgx*tgy).mean())
                    tcoh = math.sqrt((jxx - jyy)**2 + 4*jxy*jxy) / (jxx + jyy + 1e-4)
                else:
                    tcoh = 0.0

                ax1, ay1 = max(0, min(S-1, int(bx[0]/W*S))), max(0, min(S-1, int(bx[1]/H*S)))
                ax2, ay2 = max(ax1+1, min(S, int(math.ceil(bx[2]/W*S)))), max(ay1+1, min(S, int(math.ceil(bx[3]/H*S))))
                ms = maps["er_s"][ay1:ay2, ax1:ax2] > 0.5
                if ms.sum() < 15:
                    continue
                ae1m = maps["ae1_med"][ay1:ay2, ax1:ax2][ms]
                ae1n = maps["ae1_min"][ay1:ay2, ax1:ax2][ms]
                aem1m = maps["aem1_med"][ay1:ay2, ax1:ax2][ms]
                aem1n = maps["aem1_min"][ay1:ay2, ax1:ax2][ms]

                # Tangential-to-radial energy ratio inside eroded interior
                tr_ratio = float((gt_p * gt_p).mean() / ((gr_p * gr_p).mean() + 1.0))
                tr_p95 = float(np.percentile(gt_p, 95) / (np.percentile(gr_p, 95) + 1.0))
                amap_p, _ = crop_map(info["amap"], bx, W, H)

                pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
                rec = dict(
                    s=sname, f=r["file"][-8:-4], gt=gt_lbls, n_out=len(out_sc), pos=pos,
                    raw=raw, sc=d["score"], sz=sz,
                    tr_rat=tr_ratio, tr_p95=tr_p95,
                    e1_mean=float(e1_p.mean()), e1_f30=float((e1_p >= 30).mean()),
                    e12_f25=float((e12_p >= 25).mean()),
                    em1_mean=float(em1_p.mean()), em1_f20=float((em1_p >= 20).mean()),
                    tcoh=tcoh,
                    ae1_m95=float(np.percentile(ae1m, 95)),
                    ae1_mmean=float(ae1m.mean()),
                    ae1_n95=float(np.percentile(ae1n, 95)),
                    aem1_m95=float(np.percentile(aem1m, 95)),
                    aem1_mmean=float(aem1m.mean()),
                    aem1_n95=float(np.percentile(aem1n, 95)),
                    am98=float(np.percentile(amap_p, 98)),
                )
                if len(out_sc) >= 1:
                    multi_rows.append(rec)
                else:
                    empty_rows.append(rec)

for title, rows in [("MULTI-SCRATCH NUTS (5 orients tr5+dv5)", multi_rows), ("EMPTY NUTS (5 orients tr5+dv5)", empty_rows)]:
    print(f"\n=== {title} (total={len(rows)}, POS={sum(x['pos'] for x in rows)}, NEG={sum(not x['pos'] for x in rows)}) ===", flush=True)
    keys = ("raw", "tr_rat", "tr_p95", "e1_mean", "e1_f30", "e12_f25", "em1_mean", "em1_f20", "tcoh", "ae1_m95", "ae1_mmean", "ae1_n95", "aem1_m95", "aem1_mmean", "aem1_n95", "am98")
    for k in keys:
        P = [x[k] for x in rows if x["pos"]]
        N = [x[k] for x in rows if not x["pos"]]
        if P and N:
            print(f"  {k:10s} AUROC={auroc(P, N):.4f}  POS min/med/max={min(P):.3f}/{np.median(P):.3f}/{max(P):.3f}  NEG p95/max={np.percentile(N, 95):.3f}/{max(N):.3f}")
    if rows is multi_rows:
        print("  ALL 0140 POS + OTHER POS in multi_rows:")
        for x in sorted([x for x in rows if x["pos"]], key=lambda z: (z["f"], z["s"])):
            print("   POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
        print("  TOP 15 NEG in multi_rows by aem1_mmean:")
        for x in sorted([x for x in rows if not x["pos"]], key=lambda z: -z["aem1_mmean"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
        print("  TOP 15 NEG in multi_rows by tr_rat:")
        for x in sorted([x for x in rows if not x["pos"]], key=lambda z: -z["tr_rat"])[:15]:
            print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
