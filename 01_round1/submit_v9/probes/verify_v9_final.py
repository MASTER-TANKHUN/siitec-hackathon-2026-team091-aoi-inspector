"""Final verification helper for submit_v9:
  1. +-20% parameter sensitivity sweep on ALL new thresholds in v9-01 & v9-02 (train0 + dev0 non-hold)
  2. Draw publication-quality confirmation figure: figs/confirm_v9_bottle_physics.png
     showing train_0095, train_0148, dev_0086 (unseen!), and train_0017 (normal good bottle)
     with original+boxes AND full-res e_tan = max(0, |g_t| - |g_r|) physics heatmaps!
"""
import sys, math
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
from mass_p10 import cands, TR, DEV, so, CLASSES, lab

SC_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py")
PT_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")
SRC = SC_PATH.read_text(encoding="utf-8")
PT = PT_PATH.read_text(encoding="utf-8-sig")

# 1. +-20% Sensitivity Sweep on bottle images (only bottle rules changed!)
print("=== 1. +-20% SENSITIVITY SWEEP FOR v9-01 & v9-02 NEW PARAMETERS ===", flush=True)
C_tr = cands(TR, PT)
C_dv0 = cands(DEV["r0"], PT)
dv0_idx = [i for i in range(len(DEV["r0"].records)) if i not in lab.HOLD]
dv0_recs = [DEV["r0"].records[i] for i in dv0_idx]
dv0_cands = [C_dv0[i] for i in dv0_idx]

# Fast: only re-run bottle images and combine with nominal non-bottle outputs!
fn0 = so.load_code(SRC, "my_filter")
F_tr0 = so.apply_filter(fn0, TR.folder, TR.records, C_tr)
F_dv0 = so.apply_filter(fn0, DEV["r0"].folder, dv0_recs, dv0_cands)
tr0_nom = so.evaluate(TR.records, F_tr0, CLASSES)[0]
dv0_nom = so.evaluate(dv0_recs, F_dv0, CLASSES)[0]
print(f"  NOMINAL                : train0={tr0_nom:.4f} | dev0={dv0_nom:.4f}", flush=True)

tr_b_idx = [i for i, r in enumerate(TR.records) if r["category"] == "bottle"]
dv_b_idx = [i for i, r in enumerate(dv0_recs) if r["category"] == "bottle"]

sweeps = [
    ("v9-01 e1s  -20% (20.8)", "_e1s >= 26.0", "_e1s >= 20.8"),
    ("v9-01 e1s  +20% (31.2)", "_e1s >= 26.0", "_e1s >= 31.2"),
    ("v9-01 em1s -20% (11.6)", "_em1s >= 14.5", "_em1s >= 11.6"),
    ("v9-01 em1s +20% (17.4)", "_em1s >= 14.5", "_em1s >= 17.4"),
    ("v9-01 gtr  -20% (0.92)", "_gtr >= 1.15", "_gtr >= 0.92"),
    ("v9-01 gtr  +20% (1.38)", "_gtr >= 1.15", "_gtr >= 1.38"),
    ("v9-01 raw  -20% (0.032)", 'd["score"] < 0.040', 'd["score"] < 0.032'),
    ("v9-01 raw  +20% (0.048)", 'd["score"] < 0.040', 'd["score"] < 0.048'),
    ("v9-02 f12  -20% (0.088)", "_f12 >= 0.110", "_f12 >= 0.088"),
    ("v9-02 f12  +20% (0.132)", "_f12 >= 0.110", "_f12 >= 0.132"),
    ("v9-02 fm1  -20% (0.068)", "_fm1 >= 0.085", "_fm1 >= 0.068"),
    ("v9-02 fm1  +20% (0.102)", "_fm1 >= 0.085", "_fm1 >= 0.102"),
    ("v9-02 gtgr -20% (0.744)", "_gtgr >= 0.93", "_gtgr >= 0.744"),
    ("v9-02 gtgr +20% (1.116)", "_gtgr >= 0.93", "_gtgr >= 1.116"),
    ("v9-02 raw  -20% (0.024)", 'd["score"] < 0.030', 'd["score"] < 0.024'),
    ("v9-02 raw  +20% (0.036)", 'd["score"] < 0.030', 'd["score"] < 0.036'),
]

for label, old, new in sweeps:
    assert SRC.count(old) == 1, f"Expected 1 occurrence of {old}, got {SRC.count(old)}"
    s2 = SRC.replace(old, new, 1)
    fn2 = so.load_code(s2, "my_filter")
    F_tr = list(F_tr0)
    for i in tr_b_idx:
        F_tr[i] = so.check_detections(fn2(so.read_rgb(Path(TR.folder) / TR.records[i]["file"]), [dict(d, box=list(d["box"])) for d in C_tr[i]]), TR.records[i]["file"])
    F_dv = list(F_dv0)
    for i in dv_b_idx:
        F_dv[i] = so.check_detections(fn2(so.read_rgb(Path(DEV["r0"].folder) / dv0_recs[i]["file"]), [dict(d, box=list(d["box"])) for d in dv0_cands[i]]), dv0_recs[i]["file"])
    t_s = so.evaluate(TR.records, F_tr, CLASSES)[0]
    d_s = so.evaluate(dv0_recs, F_dv, CLASSES)[0]
    print(f"  {label:24s}: train0={t_s:.4f} ({t_s-tr0_nom:+.4f}) | dev0={d_s:.4f} ({d_s-dv0_nom:+.4f})", flush=True)

# 2. Draw Confirmation Figure
print("\n=== 2. DRAWING CONFIRMATION FIGURE ===", flush=True)
ns = {}
exec(SRC, ns)

cases = [
    ("train_0095 (v9-01 FIXED: inner rim chip)", TR, "train_0095.jpg"),
    ("train_0148 (v9-02 FIXED: 2nd 25x23 radial nick)", TR, "train_0148.jpg"),
    ("dev_0086 UNSEEN (v9-02 FIXED: 2nd tiny chip)", DEV["r0"], "bench_0086.jpg"),
    ("train_0017 GOOD bottle (0 FP: rings cancel!)", TR, "train_0017.jpg"),
]

rows_vis = []
for title, b, fname in cases:
    C_b = C_tr if b is TR else C_dv0
    idx = [k for k, r in enumerate(b.records) if r["file"] == fname][0]
    r, c = b.records[idx], C_b[idx]
    img = so.read_rgb(Path(b.folder) / fname)
    H, W = img.shape[:2]
    info = ns["_bottle_info"](img)
    btan = ns["_bottle_tan_maps"](img, info)
    out = fn0(img, [dict(d, box=list(d["box"])) for d in c])

    # Panel A: Original + GT (green) + v9 output (orange)
    pA = img.copy()
    for g in r["boxes"]:
        x1, y1, x2, y2 = map(int, g["box"])
        cv2.rectangle(pA, (x1, y1), (x2, y2), (50, 230, 90), 4)
    for d in out:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(pA, (x1, y1), (x2, y2), (255, 140, 0), 4)
        cv2.putText(pA, f"v9 {d['score']:.3f}", (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 140, 0), 2)

    # Panel B: Tangential excess heatmap e1 = max(0, |g_t| - |g_r|) overlaid lightly on dark gray
    e1_norm = np.clip(btan["e1"] / 150.0 * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(e1_norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    gray3 = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    pB = cv2.addWeighted(gray3, 0.30, heat, 0.70, 0)
    for d in out:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(pB, (x1, y1), (x2, y2), (0, 255, 255), 3)

    # Panel C: Zoom into rescued box (or rim section for good bottle)
    if fname == "train_0148.jpg":
        tb = r["boxes"][1]["box"]
    elif fname == "bench_0086.jpg":
        # Pick the smaller GT box (2nd tiny chip)
        tb = min([g["box"] for g in r["boxes"]], key=lambda b_: (b_[2]-b_[0])*(b_[3]-b_[1]))
    elif r["boxes"]:
        tb = r["boxes"][0]["box"]
    else:
        tb = [520, 210, 700, 390]
    gx1, gy1, gx2, gy2 = map(int, tb)
    pad = max(45, int(0.5 * max(gx2-gx1, gy2-gy1)))
    zx1, zy1, zx2, zy2 = max(0, gx1-pad), max(0, gy1-pad), min(W, gx2+pad), min(H, gy2+pad)
    pC = pB[zy1:zy2, zx1:zx2].copy()

    S = 400
    tA = cv2.resize(pA, (S, S))
    tB = cv2.resize(pB, (S, S))
    tC = cv2.resize(pC, (S, S))
    cv2.putText(tA, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(tA, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(tB, "e_tan = max(0, |g_t| - |g_r|)", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(tC, "zoom e_tan on target rim", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    rows_vis.append(np.hstack([tA, tB, tC]))

out_img = Path(r"D:\_siit_hack2026\round1_work\submit_v9\figs\confirm_v9_bottle_physics.png")
cv2.imwrite(str(out_img), cv2.cvtColor(np.vstack(rows_vis), cv2.COLOR_RGB2BGR))
print("Saved confirmation figure:", out_img, flush=True)
