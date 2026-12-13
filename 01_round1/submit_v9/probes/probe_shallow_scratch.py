"""Test the 'shallow/surface scratch' prompt hypothesis through the ACTUAL v9-02 script on train0 and dev0."""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
from mass_p10 import cands, TR, DEV, so, CLASSES, lab
from probe_tool import iou

PT_BASE = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
SRC = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")
fn = so.load_code(SRC, "my_filter")

# Also test what happens on dev0 (non-hold) and train0 for metal_nut ONLY (fast!)
tr_nut_idx = [i for i, r in enumerate(TR.records) if r["category"] == "metal_nut"]
dv_nut_idx = [i for i, r in enumerate(DEV["r0"].records) if r["category"] == "metal_nut" and i not in lab.HOLD]

def eval_nut(pt_text, tag):
    # train0 metal_nut
    C_tr = cands(TR, pt_text)
    recs_tr = [TR.records[i] for i in tr_nut_idx]
    c_tr = [C_tr[i] for i in tr_nut_idx]
    f_tr = so.apply_filter(fn, TR.folder, recs_tr, c_tr)
    _, per_tr, _ = so.evaluate(recs_tr, f_tr, [c for c in CLASSES if c.startswith("metal_nut")])
    # Check 0140#2 raw score & match
    i140 = [k for k, r in enumerate(recs_tr) if r["file"] == "train_0140.jpg"][0]
    g2 = recs_tr[i140]["boxes"][2]["box"]
    s140_2 = max((d["score"] for d in c_tr[i140] if d["label"] == "metal_nut_scratch" and iou(d["box"], g2) >= 0.3), default=0.0)
    # Check any FPs or FNs on metal_nut_scratch train0
    errs_tr = []
    for r, f in zip(recs_tr, f_tr):
        fh, ah = so.match(f, r["boxes"])
        for d, h in zip(f, fh):
            if not h and d["label"] == "metal_nut_scratch":
                errs_tr.append(f"FP:{r['file'][6:10]}({d['score']:.3f})")
        for a, h in zip(r["boxes"], ah):
            if not h and a["label"] == "metal_nut_scratch":
                errs_tr.append(f"FN:{r['file'][6:10]}")

    # dev0 metal_nut
    C_dv = cands(DEV["r0"], pt_text)
    recs_dv = [DEV["r0"].records[i] for i in dv_nut_idx]
    c_dv = [C_dv[i] for i in dv_nut_idx]
    f_dv = so.apply_filter(fn, DEV["r0"].folder, recs_dv, c_dv)
    _, per_dv, _ = so.evaluate(recs_dv, f_dv, [c for c in CLASSES if c.startswith("metal_nut")])

    s_tr = per_tr["metal_nut_scratch"]
    s_dv = per_dv["metal_nut_scratch"]
    print(f"{tag:34s} | 0140#2={s140_2:.4f} | TR sc={s_tr['tp']:2d}/{s_tr['fp']:2d}/{s_tr['fn']:2d} ({s_tr['f1']:.3f}) | DV0 sc={s_dv['tp']:2d}/{s_dv['fp']:2d}/{s_dv['fn']:2d} ({s_dv['f1']:.3f}) | tr_errs={errs_tr}", flush=True)

eval_nut(PT_BASE, "BASE")

variants = [
    "shallow scratch on metal",
    "shallow scratches on metal",
    "light shallow scratch on metal",
    "surface scratch on metal",
    "shallow surface scratch on metal",
    "fine shallow scratch on metal",
    "shallow scuff on metal",
    "shallow scrape on metal",
]
for v in variants:
    pt2 = PT_BASE.rstrip() + "\n" + v + "\n"
    eval_nut(pt2, "+ " + v)
