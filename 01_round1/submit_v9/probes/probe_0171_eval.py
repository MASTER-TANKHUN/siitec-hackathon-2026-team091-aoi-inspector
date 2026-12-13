"""Probe: Test replacing 'deformed metal tip' in [metal_nut_bent] with broader wing/tab/corner/lug bent prompts
so that train_0171's IoU=0.349 box survives NMS!
Checks:
  1. First inspect bent_roi on train_0171 (from _nut_info) and its IoU with [214, 40, 556, 277]
  2. Test candidate replacement prompts on train_0171 (does an IoU>=0.30 box survive NMS?) AND on ALL 14
     train0 bent images (do ALL 14 have an IoU>=0.30 candidate?!)
  3. For any prompt where ALL 14/14 train0 bent images have IoU>=0.30 candidates, run ACTUAL v9-02 my_filter
     across ALL 4 metal_nut classes on train0 AND dev0 (non-hold)!
"""
import sys
from pathlib import Path
import torch, torchvision

sys.path.insert(0, r"D:\_siit_hack2026\round1_work")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6\p11")
import harness as h, lab
from mass_p10 import cands, TR, DEV, so, CLASSES
from probe_tool import iou

PT_BASE = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt").read_text(encoding="utf-8-sig")
SRC = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")
ns = {}
exec(SRC, ns)
fn = ns["my_filter"]

# 1. Inspect _nut_info bent_rois on train_0171
i171 = [k for k, r in enumerate(TR.records) if r["file"] == "train_0171.jpg"][0]
img171 = so.read_rgb(Path(TR.folder) / "train_0171.jpg")
info171 = ns["_nut_info"](img171)
gt171 = TR.records[i171]["boxes"][0]["box"]
print(f"train_0171 clean_s_peak={info171['clean_s_peak']:.1f}, bent_rois={info171['bent_rois'][:3]}")
if info171["bent_rois"]:
    broi = info171["bent_rois"][0][3]
    print(f"  IoU(bent_roi, GT)={iou(broi, gt171):.3f}, IoU(bent_roi, [214,40,556,277])={iou(broi, [214, 40, 556, 277]):.3f}, IoU(bent_roi, [220,41,520,196])={iou(broi, [220, 41, 520, 196]):.3f}")

# 2. Fast check: which bent prompt(s) give IoU>=0.30 candidates on ALL 14/14 train0 bent images (including 0171!)
F = TR.finder
nut_idx = [i for i, r in enumerate(TR.records) if r["category"] == "metal_nut"]
ii = torch.tensor(nut_idx, device=F.device)
emb, shift, scale, boxes = (TR.cache[k][ii] for k in ("emb", "shift", "scale", "boxes"))
neg_q = F.text(["a clean metal nut"])
neg_s = ((torch.einsum("npd,qd->npq", emb, neg_q) + shift[..., None]) * scale[..., None]).float().sigmoid().amax(-1)

bent_hyps = [
    ["deformed metal tip"],        # BASE
    ["bent metal wing"],
    ["bent metal tab"],
    ["crushed metal corner"],
    ["bent metal arm"],
    ["bent metal prong"],
    ["bent metal lug"],
    ["bent metal tooth"],
    ["bent metal part"],
    ["crushed metal wing"],
    ["crushed metal tab"],
    ["deformed metal wing"],
    ["deformed metal tab"],
    ["deformed metal lobe"],
    ["warped metal tab"],
    ["warped metal wing"],
    ["bent steel tab"],
    ["bent steel wing"],
    ["damaged metal tab"],
    ["damaged metal wing"],
    ["bent metal bracket"],
    ["bent metal ear"],
    ["bent metal fin"],
    ["deformed metal ear"],
    ["bent metal corner"],
    ["twisted metal tab"],
    ["twisted metal wing"],
    ["bent metal wing", "bent metal tab"],
    ["bent metal wing", "crushed metal corner"],
    ["bent metal tab", "crushed metal corner"],
    ["deformed metal wing", "bent metal tab"],
    ["crushed metal corner", "bent metal arm"],
]

def check_prompt_set(pos_list):
    q = F.text(pos_list)
    s = ((torch.einsum("npd,qd->npq", emb, q) + shift[..., None]) * scale[..., None]).float().sigmoid().amax(-1)
    s = torch.where(neg_s > s, torch.zeros_like(s), s)
    v, top = s.topk(100, dim=1)
    bx = torch.gather(boxes, 1, top[..., None].expand(-1, -1, 4))
    pic = torch.arange(len(nut_idx), device=s.device)[:, None].expand_as(v)
    keep = torchvision.ops.batched_nms(bx.reshape(-1, 4), v.reshape(-1), pic.reshape(-1), 0.3)
    per_pic = [[] for _ in nut_idx]
    for n, sc, b_i in zip(pic.reshape(-1)[keep].tolist(), v.reshape(-1)[keep].tolist(), bx.reshape(-1, 4)[keep].tolist()):
        if len(per_pic[n]) < 10 and sc > 0.005:
            per_pic[n].append((sc, b_i))
    hit_bent = 0
    tot_bent = 0
    miss_ids = []
    s171 = (0.0, 0.0, 0)
    for k_i, orig_i in enumerate(nut_idx):
        r = TR.records[orig_i]
        for g in r["boxes"]:
            if g["label"] != "metal_nut_bent":
                continue
            tot_bent += 1
            best = max(((sc, iou(bb, g["box"]), rk+1) for rk, (sc, bb) in enumerate(per_pic[k_i]) if iou(bb, g["box"]) >= 0.3), default=None)
            if best is not None:
                hit_bent += 1
                if r["file"] == "train_0171.jpg":
                    s171 = best
            else:
                miss_ids.append(r["file"][6:10])
    return hit_bent, tot_bent, miss_ids, s171

print("\n=== STEP 2: Candidate coverage across ALL 14 train0 metal_nut_bent images ===", flush=True)
survivors = []
for pl in bent_hyps:
    hb, tb, miss, s171 = check_prompt_set(pl)
    tag = " + ".join(pl)
    print(f"  {tag:44s} | {hb:2d}/{tb} | 0171={s171[0]:.4f}(iou={s171[1]:.2f},rk={s171[2]}) | miss={miss}", flush=True)
    if hb == tb:
        survivors.append(pl)

# 3. For all 14/14 survivors (plus baseline), run ACTUAL v9-02 filter on train0 + dev0 (ALL 4 metal_nut classes!)
print(f"\n=== STEP 3: Full 4-class metal_nut eval (v9-02 script) on {len(survivors)} 14/14 survivors ===", flush=True)
nut_classes = [c for c in CLASSES if c.startswith("metal_nut")]
tr_nut_idx = [i for i, r in enumerate(TR.records) if r["category"] == "metal_nut"]
dv_nut_idx = [i for i, r in enumerate(DEV["r0"].records) if r["category"] == "metal_nut" and i not in lab.HOLD]

def eval_bent_replacement(pos_list, tag):
    rep = "[metal_nut_bent]\n" + "\n".join(pos_list) + "\n- a clean metal nut"
    pt2 = PT_BASE.replace("[metal_nut_bent]\r\ndeformed metal tip\r\n- a clean metal nut", rep)
    if pt2 == PT_BASE:
        pt2 = PT_BASE.replace("[metal_nut_bent]\ndeformed metal tip\n- a clean metal nut", rep)
    # train0
    C_tr = cands(TR, pt2)
    recs_tr = [TR.records[i] for i in tr_nut_idx]
    c_tr = [C_tr[i] for i in tr_nut_idx]
    f_tr = so.apply_filter(fn, TR.folder, recs_tr, c_tr)
    sc_tr, per_tr, _ = so.evaluate(recs_tr, f_tr, nut_classes)
    # dev0
    C_dv = cands(DEV["r0"], pt2)
    recs_dv = [DEV["r0"].records[i] for i in dv_nut_idx]
    c_dv = [C_dv[i] for i in dv_nut_idx]
    f_dv = so.apply_filter(fn, DEV["r0"].folder, recs_dv, c_dv)
    sc_dv, per_dv, _ = so.evaluate(recs_dv, f_dv, nut_classes)
    b_tr = per_tr["metal_nut_bent"]
    s_tr = per_tr["metal_nut_scratch"]
    c_tr_m = per_tr["metal_nut_color"]
    b_dv = per_dv["metal_nut_bent"]
    s_dv = per_dv["metal_nut_scratch"]
    c_dv_m = per_dv["metal_nut_color"]
    print(f"  {tag:42s} | TR4={sc_tr:.4f} (b={b_tr['tp']}/{b_tr['fp']}/{b_tr['fn']} s={s_tr['tp']}/{s_tr['fp']}/{s_tr['fn']} c={c_tr_m['tp']}/{c_tr_m['fp']}/{c_tr_m['fn']}) | DV0_4={sc_dv:.4f} (b={b_dv['f1']:.3f} s={s_dv['f1']:.3f} c={c_dv_m['f1']:.3f})", flush=True)

eval_bent_replacement(["deformed metal tip"], "BASE (deformed metal tip)")
for pl in survivors:
    eval_bent_replacement(pl, " + ".join(pl))
