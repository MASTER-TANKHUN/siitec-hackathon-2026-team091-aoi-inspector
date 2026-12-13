"""Check edge cases (dv 0096, tr_r90 0048, normal-gated bottles, and exact box selection on 0095/0059/0089/0148/0086)
across ALL 5 orientations of train5 and dev5 (excluding lab.HOLD)."""
import sys, math
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
from mass_p10 import cands, TR, DEV, so, lab
from probe_tool import hooked, iou

PT = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
SRC = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")
ns = {"_DBG": []}
exec(compile(hooked(SRC), "probe", "exec"), ns)

def bottle_etan(img, info):
    H, W = img.shape[:2]
    cx, cy, rad = info["cx"] * W, info["cy"] * H, info["rad"] * W
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_s = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
    g_m = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gxm = cv2.Sobel(g_m, cv2.CV_32F, 1, 0, ksize=3)
    gym = cv2.Sobel(g_m, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    inv_r = 1.0 / np.maximum(rr, 1.0)
    ct, st = dx * inv_r, dy * inv_r
    rim_m = ((rr >= 0.35 * rad) & (rr <= 0.96 * rad)).astype(np.float32)
    g_tan = np.abs(-gx * st + gy * ct) * rim_m
    g_rad = np.abs(gx * ct + gy * st) * rim_m
    e1 = np.maximum(0.0, g_tan - g_rad)
    e12 = np.maximum(0.0, g_tan - 1.2 * g_rad)
    gtm = np.abs(-gxm * st + gym * ct) * rim_m
    grm = np.abs(gxm * ct + gym * st) * rim_m
    em1 = np.maximum(0.0, gtm - grm)
    return e1, e12, em1, g_tan, g_rad

TR5 = {"r0": TR}
for o in ("r90", "r180", "r270", "mirror"):
    TR5[o] = lab.bench(f"trainrot_{o}")

# Check Part 1 (empty-output bottles, not is_cavity_dirty) with candidate selection
print("=== CHECK PART 1: Empty-output clean-cavity bottles ===")
p1_hits = []
p1_near = []
for grp, bdict in [("tr", TR5), ("dv", DEV)]:
    for o, b in bdict.items():
        C = cands(b, PT)
        for i, (r, c) in enumerate(zip(b.records, C)):
            if r["category"] != "bottle" or (grp == "dv" and i in lab.HOLD):
                continue
            img = so.read_rgb(Path(b.folder) / r["file"])
            H, W = img.shape[:2]
            ns["_DBG"].clear()
            out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in c])
            if out:
                continue
            info = ns["_DBG"][-1][0] if ns["_DBG"] else ns["_bottle_info"](img)
            is_dirty = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
            gt_lbls = "/".join(sorted({g["label"][7:] for g in r["boxes"]})) or "good"
            if r["file"][-8:-4] in ("0096", "0095", "0059", "0089") and o == "r0":
                print(f"  [diag {grp}_{o} {r['file'][-8:-4]}] gt={gt_lbls} is_dirty={is_dirty} inner_p98={info['inner_p98']:.1f} prot={info['protrude_frac']:.4f} img_sc={info['img_score']:.1f}")
            if is_dirty:
                continue
            e1, e12, em1, g_tan, g_rad = bottle_etan(img, info)
            gts_s = [g["box"] for g in r["boxes"] if g["label"] == "bottle_broken_small"]
            best = None
            for d in c:
                if d["label"] != "bottle_broken_small" or d["score"] < 0.04:
                    continue
                bx = d["box"]
                sz = (bx[2]-bx[0])*(bx[3]-bx[1])/(W*H)
                if not (0.005 <= sz <= 0.15):
                    continue
                cx_b, cy_b = (bx[0]+bx[2])/(2*W), (bx[1]+bx[3])/(2*H)
                r_rel = math.hypot(cx_b - info["cx"], cy_b - info["cy"]) / max(info["rad"], 1e-6)
                if r_rel < 0.25:
                    continue
                x1, y1, x2, y2 = max(0, int(bx[0])), max(0, int(bx[1])), min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                e1_p = e1[y1:y2, x1:x2]
                em1_p = em1[y1:y2, x1:x2]
                gt_p = g_tan[y1:y2, x1:x2]
                gr_p = g_rad[y1:y2, x1:x2]
                e1s = float(e1_p[e1_p >= 50.0].sum()) / 1000.0
                em1s = float(em1_p[em1_p >= 35.0].sum()) / 1000.0
                gtr = float(np.percentile(gt_p, 99) / (np.percentile(gr_p, 95) + 1.0))
                pos = any(iou(bx, g) >= 0.3 for g in gts_s)
                # Score candidate by geometric mean / sum of evidence
                rk = e1s * min(gtr, 2.5)
                row = (rk, e1s, em1s, gtr, d["score"], sz, pos, f"{grp}_{o}", r["file"][-8:-4], gt_lbls, max((iou(bx, g) for g in gts_s), default=0.0))
                if best is None or row[0] > best[0]:
                    best = row
            if best is not None:
                if best[1] >= 28.0 and best[2] >= 15.0 and best[3] >= 1.15:
                    p1_hits.append(best)
                elif best[1] >= 15.0 or best[2] >= 10.0:
                    p1_near.append(best)

print(f"Part 1 HITS ({len(p1_hits)}):")
for x in sorted(p1_hits, key=lambda z: (z[7], z[8])):
    print(f"  {'TP' if x[6] else 'FP'} {x[7]:9s} {x[8]} gt={x[9]:12s} iou={x[10]:.2f} raw={x[4]:.4f} sz={x[5]:.3f} e1s={x[1]:.1f} em1s={x[2]:.1f} gtr={x[3]:.2f}")
print(f"Part 1 NEAREST NON-HITS (top 10 by e1s):")
for x in sorted(p1_near, key=lambda z: -z[1])[:10]:
    print(f"  {'TP' if x[6] else 'NG'} {x[7]:9s} {x[8]} gt={x[9]:12s} iou={x[10]:.2f} raw={x[4]:.4f} sz={x[5]:.3f} e1s={x[1]:.1f} em1s={x[2]:.1f} gtr={x[3]:.2f}")

# Check Part 2 (2nd tiny rim nick on clean-cavity broken_small bottles)
print("\n=== CHECK PART 2: Second tiny rim nick on clean-cavity broken_small bottles ===")
p2_hits = []
p2_near = []
for grp, bdict in [("tr", TR5), ("dv", DEV)]:
    for o, b in bdict.items():
        C = cands(b, PT)
        for i, (r, c) in enumerate(zip(b.records, C)):
            if r["category"] != "bottle" or (grp == "dv" and i in lab.HOLD):
                continue
            img = so.read_rgb(Path(b.folder) / r["file"])
            H, W = img.shape[:2]
            ns["_DBG"].clear()
            out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in c])
            out_bs = [o_d for o_d in out if o_d["label"] == "bottle_broken_small"]
            if not out_bs:
                continue
            info = ns["_DBG"][-1][0]
            is_dirty = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
            gt_lbls = "/".join(sorted({g["label"][7:] for g in r["boxes"]})) or "good"
            if r["file"][-8:-4] in ("0048", "0086", "0148") and o in ("r0", "r90", "mirror"):
                print(f"  [diag2 {grp}_{o} {r['file'][-8:-4]}] gt={gt_lbls} is_dirty={is_dirty} inner_p98={info['inner_p98']:.1f} n_out_bs={len(out_bs)}")
            if is_dirty:
                continue
            e1, e12, em1, g_tan, g_rad = bottle_etan(img, info)
            gts_s = [g["box"] for g in r["boxes"] if g["label"] == "bottle_broken_small"]
            unmatched_gts = [g for g in gts_s if not any(iou(o_d["box"], g) >= 0.3 for o_d in out_bs)]
            for d in c:
                if d["label"] != "bottle_broken_small" or d["score"] < 0.025:
                    continue
                bx = d["box"]
                if any(iou(bx, o_d["box"]) >= 0.15 or ns["_contain_frac"](bx, o_d["box"]) >= 0.5 or ns["_contain_frac"](o_d["box"], bx) >= 0.5 for o_d in out_bs):
                    continue
                sz = (bx[2]-bx[0])*(bx[3]-bx[1])/(W*H)
                if not (0.0005 <= sz <= 0.0030):
                    continue
                cx_b, cy_b = (bx[0]+bx[2])/(2*W), (bx[1]+bx[3])/(2*H)
                r_rel = math.hypot(cx_b - info["cx"], cy_b - info["cy"]) / max(info["rad"], 1e-6)
                if r_rel < 0.45 or r_rel > 0.95:
                    continue
                x1, y1, x2, y2 = max(0, int(bx[0])), max(0, int(bx[1])), min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                e12_p = e12[y1:y2, x1:x2]
                em1_p = em1[y1:y2, x1:x2]
                gt_p = g_tan[y1:y2, x1:x2]
                gr_p = g_rad[y1:y2, x1:x2]
                f12 = float((e12_p >= 25.0).mean())
                fm1 = float((em1_p >= 20.0).mean())
                gtgr = float(np.percentile(gt_p, 98) / (np.percentile(gr_p, 95) + 1.0))
                pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
                row = (f12, fm1, gtgr, d["score"], sz, pos, f"{grp}_{o}", r["file"][-8:-4], gt_lbls, max((iou(bx, g) for g in unmatched_gts), default=0.0))
                if f12 >= 0.115 and fm1 >= 0.095 and gtgr >= 0.93:
                    p2_hits.append(row)
                elif f12 >= 0.07 or (gtgr >= 0.90 and fm1 >= 0.05):
                    p2_near.append(row)

print(f"Part 2 HITS ({len(p2_hits)}):")
for x in sorted(p2_hits, key=lambda z: (z[6], z[7])):
    print(f"  {'TP' if x[5] else 'FP'} {x[6]:9s} {x[7]} gt={x[8]:12s} iou={x[9]:.2f} raw={x[3]:.4f} sz={x[4]:.4f} f12={x[0]:.3f} fm1={x[1]:.3f} gtgr={x[2]:.3f}")
print(f"Part 2 NEAREST NON-HITS (top 12 by f12):")
for x in sorted(p2_near, key=lambda z: -z[0])[:12]:
    print(f"  {'TP' if x[5] else 'NG'} {x[6]:9s} {x[7]} gt={x[8]:12s} iou={x[9]:.2f} raw={x[3]:.4f} sz={x[4]:.4f} f12={x[0]:.3f} fm1={x[1]:.3f} gtgr={x[2]:.3f}")
