"""Probe: Two principled hypotheses for train_0140#3 (and metal_nut_scratch generalization):
  Part A (Physics): Full-res polar lathe-ring subtraction (subtract masked per-radius median in polar (theta, r)
                    at full resolution so concentric lathe grooves cancel cleanly while even shallow 20-35 deg
                    scratches survive!), tested on ALL 5 orientations of train5 + dev5 (excl. HOLD).
  Part B (Prompts): Test ~18 physically descriptive English prompts for light/scuffed/fine metal scratches
                    using cached OWLv2 embeddings, checking 0140#3 raw score vs good-nut max score on train0 & dev0.
"""
import sys, math
from pathlib import Path
import numpy as np
import cv2
import torch, torchvision

sys.path.insert(0, r"D:\_siit_hack2026\round1_work")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
import harness as h, lab
from mass_p10 import cands, TR, DEV, so
from probe_tool import hooked, iou, auroc

PT_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")
SRC_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py")
PT = PT_PATH.read_text(encoding="utf-8-sig")
SRC = SRC_PATH.read_text(encoding="utf-8")

# ---------------- PART B FIRST (FAST, ~5s): Scratch Prompt Probe ----------------
print("=== PART B: SCRATCH PROMPT PROBE (cached embeddings, train0 + dev0) ===", flush=True)
P_base = h.parse_prompts(PT, TR.classes)
F = TR.finder

# Target GTs to track in train0 and dev0 (non-hold)
def eval_scratch_prompts(pos_list, b, excl=set()):
    idx = [i for i, r in enumerate(b.records) if r["category"] == "metal_nut" and i not in excl]
    ii = torch.tensor(idx, device=F.device)
    emb, shift, scale, boxes = (b.cache[k][ii] for k in ("emb", "shift", "scale", "boxes"))
    def scores(texts):
        q = F.text(texts)
        return ((torch.einsum("npd,qd->npq", emb, q) + shift[..., None]) * scale[..., None]).float().sigmoid()
    negs = [p[1:].strip() for c in P_base if c.startswith("metal_nut") for p in P_base[c] if p.startswith("-")]
    neg = scores(negs).amax(-1) if negs else None
    s = scores(pos_list).amax(-1)
    if neg is not None:
        s = torch.where(neg > s, torch.zeros_like(s), s)
    v, top = s.topk(100, dim=1)
    bx = torch.gather(boxes, 1, top[..., None].expand(-1, -1, 4))
    pic = torch.arange(len(idx), device=s.device)[:, None].expand_as(v)
    keep = torchvision.ops.batched_nms(bx.reshape(-1, 4), v.reshape(-1), pic.reshape(-1), 0.3)
    per_pic = [[] for _ in idx]
    for n, sc, b_i in zip(pic.reshape(-1)[keep].tolist(), v.reshape(-1)[keep].tolist(), bx.reshape(-1, 4)[keep].tolist()):
        if len(per_pic[n]) < 10 and sc > 0.005:
            per_pic[n].append((sc, b_i))

    # Measure: 0140#2 (3rd GT), max on good nuts (sz in [0.021, 0.38]), and dev missed scratches
    good_max = 0.0
    bent_max = 0.0
    target_sc = {}
    for k_i, orig_i in enumerate(idx):
        r = b.records[orig_i]
        H, W = r["height"], r["width"]
        gtl = {g["label"] for g in r["boxes"]}
        valid = [(sc, bb) for sc, bb in per_pic[k_i] if 0.021 <= (bb[2]-bb[0])*(bb[3]-bb[1])/(W*H) <= 0.38]
        if not gtl and valid:
            good_max = max(good_max, valid[0][0])
        if gtl == {"metal_nut_bent"} and valid:
            bent_max = max(bent_max, valid[0][0])
        fid = r["file"][-8:-4]
        if fid in ("0140", "0177", "0181", "0186"):
            for gj, g in enumerate(r["boxes"]):
                if g["label"] != "metal_nut_scratch": continue
                best_hit = max((sc for sc, bb in valid if iou(bb, g["box"]) >= 0.3), default=0.0)
                target_sc[f"{fid}#{gj}"] = round(best_hit, 4)
    return good_max, bent_max, target_sc

base_pos = [p for p in P_base["metal_nut_scratch"] if not p.startswith("-")]
g0, b0, t0 = eval_scratch_prompts(base_pos, TR)
dg0, db0, dt0 = eval_scratch_prompts(base_pos, DEV["r0"], lab.HOLD)
print(f"BASE {base_pos}:")
print(f"  TR good_max={g0:.4f} bent_max={b0:.4f} targets={t0}")
print(f"  DV good_max={dg0:.4f} bent_max={db0:.4f} targets={dt0}", flush=True)

scratch_hyps = [
    "scuffed metal surface",
    "scraped metal surface",
    "light scuff on metal",
    "white scratch on metal",
    "pale scratch on metal",
    "fine scratches on metal",
    "parallel scratches on metal",
    "diagonal scratch on metal",
    "shallow scratch on metal",
    "abrasion mark on metal",
    "surface scrape on metal",
    "metal scuff mark",
    "bright scratch on metal",
    "thin white scratch on metal",
    "scratched metallic finish",
    "faint scratch on steel",
    "scrape marks on metal nut",
    "scuff marks on metal",
]

for ph in scratch_hyps:
    g, bm, t = eval_scratch_prompts(base_pos + [ph], TR)
    dg, dbm, dt = eval_scratch_prompts(base_pos + [ph], DEV["r0"], lab.HOLD)
    d140 = t.get("0140#2", 0.0)
    flag = " <<<" if d140 > t0["0140#2"] + 0.005 and g <= g0 + 0.015 else ""
    print(f"  + {ph:28s} | TR 0140#2={d140:.4f} good={g:.4f} | DV good={dg:.4f} 177={dt.get('0177#0',0):.4f} 181={dt.get('0181#0',0):.4f}{flag}", flush=True)

# ---------------- PART A: Full-Res Polar Lathe-Ring Subtraction Physics ----------------
print("\n=== PART A: FULL-RES POLAR LATHE-RING SUBTRACTION (train5 + dev5) ===", flush=True)
ns = {"_DBG": []}
exec(compile(hooked(SRC), "probe", "exec"), ns)

def nut_polar_lathe_residual(img, info):
    """Unwrap nut at full-res polar (theta, r), subtract masked per-radius median (cancels ALL
    concentric lathe turning rings regardless of angle!), and also compare against 4-fold rotated
    polar slices (+/-90, 180 deg) so any 4-fold symmetric geometry cancels too."""
    H, W = img.shape[:2]
    cx, cy = info["cx"] * W, info["cy"] * H
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    m_small = ns["_part_mask"](small, bright_bg=False)
    m_f = cv2.resize(m_small, (W, H), interpolation=cv2.INTER_NEAREST)
    k_er = max(17, int(min(H, W) * 0.035))
    er = cv2.erode(m_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))).astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rad = min(H, W) * 0.5
    A = 720  # 0.5 deg per row
    R = int(round(rad))
    pol_g = cv2.warpPolar(gray, (R, A), (cx, cy), rad, cv2.WARP_POLAR_LINEAR)
    pol_m = cv2.warpPolar(er, (R, A), (cx, cy), rad, cv2.WARP_POLAR_LINEAR) > 0.5

    # Per-radius masked median over all angles inside the nut mask
    # (Removes concentric lathe turning rings 100%!)
    med_r = np.zeros(R, dtype=np.float32)
    mad_r = np.ones(R, dtype=np.float32)
    for r_i in range(R):
        vals = pol_g[:, r_i][pol_m[:, r_i]]
        if vals.size >= 40:
            md = float(np.median(vals))
            med_r[r_i] = md
            mad_r[r_i] = max(3.0, float(np.median(np.abs(vals - md))))
    # Also allow +/- 2 px radial shift tolerance around med_r (handles slight eccentricity!)
    med_row = med_r[None, :]
    k5 = np.ones((1, 5), np.uint8)
    med_hi = cv2.dilate(med_row, k5)
    med_lo = cv2.erode(med_row, k5)
    # Signed residual outside radial-shifted ring envelope
    res_hi = np.maximum(0.0, pol_g - med_hi) * pol_m
    res_lo = np.maximum(0.0, med_lo - pol_g) * pol_m
    res_abs = res_hi + res_lo

    # Also 4-fold angular subtraction in polar (shift by A//4 = 180 rows = 90 deg!)
    # This removes 4-fold symmetric shading / flange contours too!
    r90 = np.roll(pol_g, A // 4, axis=0)
    r180 = np.roll(pol_g, A // 2, axis=0)
    r270 = np.roll(pol_g, 3 * A // 4, axis=0)
    # 5x5 morph tolerance in polar (2.5 deg x 2 px)
    k55 = np.ones((5, 5), np.uint8)
    d_sym_p = []
    for rp in (r90, r180, r270):
        d_sym_p.append(np.maximum(0.0, pol_g - cv2.dilate(rp, k55)) + np.maximum(0.0, cv2.erode(rp, k55) - pol_g))
    sym_med_p = np.median(np.stack(d_sym_p, axis=0), axis=0) * pol_m

    # High-pass along theta (removes slow 360-deg illumination shading while keeping sharp scratches!)
    # Subtract 25-row (~12.5 deg) angular Gaussian blur along axis 0!
    pol_g_fill = np.where(pol_m, pol_g, med_row)
    ang_blur = cv2.GaussianBlur(np.pad(pol_g_fill, ((20, 20), (0, 0)), mode="wrap"), (1, 31), 0)[20:-20]
    ang_hp = np.abs(pol_g - ang_blur) * pol_m
    # Also positive (bright scratch) high-pass along angle, combined with 4-fold residual
    ang_hp_hi = np.maximum(0.0, pol_g - ang_blur) * pol_m

    # Map back to Cartesian
    def back(pm):
        c = cv2.warpPolar(pm.astype(np.float32), (W, H), (cx, cy), rad, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
        return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)

    c_res = back(res_abs)
    c_ahp = back(ang_hp)
    c_ahphi = back(ang_hp_hi)
    c_sym = back(sym_med_p)
    # Combined: sharp angular high-pass AND asymmetric vs 4-fold
    c_both = back(np.minimum(ang_hp, sym_med_p))

    return {"er": er, "c_res": c_res, "c_ahp": c_ahp, "c_ahphi": c_ahphi, "c_sym": c_sym, "c_both": c_both}

TR5 = {"r0": TR}
for o in ("r90", "r180", "r270", "mirror"):
    TR5[o] = lab.bench(f"trainrot_{o}")

multi_rows = []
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
            if not out_sc:
                continue
            gts_sc = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
            unmatched_gts = [g for g in gts_sc if not any(iou(o_d["box"], g) >= 0.3 for o_d in out_sc)]
            gt_lbls = "/".join(sorted({g["label"][10:] for g in r["boxes"]})) or "good"

            maps = nut_polar_lathe_residual(img, info)
            for d in scored:
                if d["label"] != "metal_nut_scratch":
                    continue
                bx = d["box"]
                if any(iou(bx, o_d["box"]) >= 0.3 for o_d in out):
                    continue
                raw = d.get("orig_sc", d["score"])
                if raw < 0.035:
                    continue
                sz = d["_sz"]
                if not (0.021 <= sz <= 0.38):
                    continue
                x1, y1 = max(0, int(bx[0])), max(0, int(bx[1]))
                x2, y2 = min(W, int(math.ceil(bx[2]))), min(H, int(math.ceil(bx[3])))
                m_f = maps["er"][y1:y2, x1:x2] > 0.5
                if m_f.sum() < 200:
                    continue
                # Linear straight-edge coherence on c_ahp (ONLY non-concentric residual!)
                ahp_box = maps["c_ahp"][y1:y2, x1:x2]
                gx = cv2.Sobel(ahp_box, cv2.CV_32F, 1, 0, ksize=3)[m_f]
                gy = cv2.Sobel(ahp_box, cv2.CV_32F, 0, 1, ksize=3)[m_f]
                jxx, jyy, jxy = float((gx*gx).mean()), float((gy*gy).mean()), float((gx*gy).mean())
                rcoh = math.sqrt((jxx - jyy)**2 + 4*jxy*jxy) / (jxx + jyy + 1e-4)

                res_p = maps["c_res"][y1:y2, x1:x2][m_f]
                ahp_p = ahp_box[m_f]
                ahphi_p = maps["c_ahphi"][y1:y2, x1:x2][m_f]
                both_p = maps["c_both"][y1:y2, x1:x2][m_f]
                pos = any(iou(bx, g) >= 0.3 for g in unmatched_gts)
                multi_rows.append(dict(
                    s=sname, f=r["file"][-8:-4], gt=gt_lbls, pos=pos, raw=raw, sz=sz,
                    res98=float(np.percentile(res_p, 98)),
                    ahp98=float(np.percentile(ahp_p, 98)),
                    ahp_f18=float((ahp_p >= 18).mean()),
                    ahphi98=float(np.percentile(ahphi_p, 98)),
                    both98=float(np.percentile(both_p, 98)),
                    both_f15=float((both_p >= 15).mean()),
                    rcoh=rcoh,
                ))

print(f"MULTI-SCRATCH NUTS total={len(multi_rows)}, POS={sum(x['pos'] for x in multi_rows)}, NEG={sum(not x['pos'] for x in multi_rows)}")
for k in ("raw", "res98", "ahp98", "ahp_f18", "ahphi98", "both98", "both_f15", "rcoh"):
    P = [x[k] for x in multi_rows if x["pos"]]
    N = [x[k] for x in multi_rows if not x["pos"]]
    print(f"  {k:9s} AUROC={auroc(P, N):.4f}  POS min/med/max={min(P):.3f}/{np.median(P):.3f}/{max(P):.3f}  NEG p95/max={np.percentile(N, 95):.3f}/{max(N):.3f}")
print("  0140 POS rows:")
for x in multi_rows:
    if x["pos"] and x["f"] == "0140":
        print("   POS", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("  TOP 10 NEG by both98:")
for x in sorted([x for x in multi_rows if not x["pos"]], key=lambda z: -z["both98"])[:10]:
    print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("  TOP 10 NEG by rcoh:")
for x in sorted([x for x in multi_rows if not x["pos"]], key=lambda z: -z["rcoh"])[:10]:
    print("   NEG", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
