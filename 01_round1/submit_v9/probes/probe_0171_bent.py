"""Probe: Inspect ALL 3600 OWLv2 patch boxes on train_0171 (and other missed metal_nut_bent in train5/dev5)
to understand why NO_CAND happens under 'deformed metal tip' and what semantically meaningful bent prompts
promote an IoU>=0.30 patch box above the narrow tip box in NMS!
"""
import sys
from pathlib import Path
import torch, torchvision

sys.path.insert(0, r"D:\_siit_hack2026\round1_work")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
import harness as h, lab

PT_PATH = Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")
PT = PT_PATH.read_text(encoding="utf-8-sig")

b = lab.bench("train")
P = h.parse_prompts(PT, b.classes)
F = b.finder

def iou_t(boxes, g):
    g = torch.tensor(g, dtype=boxes.dtype, device=boxes.device)[None]
    return torchvision.ops.box_iou(boxes, g)[:, 0]

# 1. Inspect train_0171 patch boxes with IoU >= 0.30
i = [k for k, r in enumerate(b.records) if r["file"] == "train_0171.jpg"][0]
r = b.records[i]
gt = r["boxes"][0]["box"]
boxes = b.cache["boxes"][i].float()
emb = b.cache["emb"][i]
shift = b.cache["shift"][i]
scale = b.cache["scale"][i]

ious = iou_t(boxes, gt)
ok_idx = torch.nonzero(ious >= 0.30)[:, 0]
print(f"train_0171 GT={gt} -> {len(ok_idx)} patch boxes with IoU>=0.30, max IoU={float(ious.max()):.3f}")

def score_texts(texts):
    q = F.text(texts)
    return ((torch.einsum("pd,qd->pq", emb, q) + shift[:, None]) * scale[:, None]).float().sigmoid().amax(-1)

neg_s = score_texts(["a clean metal nut"])
base_pos = score_texts(["deformed metal tip"])
base_eff = torch.where(neg_s > base_pos, torch.zeros_like(base_pos), base_pos)

# Print top 15 patch boxes with IoU >= 0.30 sorted by IoU
for idx in ok_idx[torch.argsort(ious[ok_idx], descending=True)[:15]]:
    idx = int(idx)
    bx = [round(x, 1) for x in boxes[idx].tolist()]
    print(f"  patch {idx:4d} IoU={float(ious[idx]):.3f} base_pos={float(base_pos[idx]):.4f} neg={float(neg_s[idx]):.4f} box={bx}")

# Also inspect top 10 overall boxes under base prompt on train_0171
top10 = torch.argsort(base_eff, descending=True)[:10]
print("\nTop 10 boxes on train_0171 under 'deformed metal tip' (after neg):")
for rank, idx in enumerate(top10, 1):
    idx = int(idx)
    bx = [round(x, 1) for x in boxes[idx].tolist()]
    print(f"  #{rank:2d} patch {idx:4d} eff={float(base_eff[idx]):.4f} IoU={float(ious[idx]):.3f} box={bx}")

# 2. Check physical/geometric English prompt hypotheses for bent metal nut flange/corner/section
# (Not random spam: specifically testing holistic vs local-tip phrasing to test NMS competition hypothesis)
hypotheses = [
    "deformed metal tip",              # baseline
    "bent metal nut",                  # holistic nut
    "bent metal flange",               # flange (wider than tip)
    "bent metal wing",                 # wing
    "bent metal ear",                  # ear
    "bent corner on metal nut",        # corner
    "bent edge of metal nut",          # edge
    "bent metal tab",                  # tab
    "crushed metal corner",            # crushed corner
    "warped metal flange",             # warped flange
    "deformed metal nut",              # deformed whole/part
    "damaged metal lobe",              # lobe
    "folded metal edge",               # folded edge
    "dented metal edge",               # dented edge
    "twisted metal nut",               # twisted
    "deformed metal corner",           # corner
    "misshapen metal nut",             # misshapen
    "bent metal projection",           # projection
    "deformed metal protrusion",       # protrusion
    "damaged metal corner",            # corner
]

print("\nTesting prompt hypotheses on train_0171 (standalone AND added to 'deformed metal tip'):")
for mode in ("ADD", "REPLACE"):
    print(f"\n--- Mode: {mode} ---")
    for ph in hypotheses:
        if mode == "ADD" and ph == "deformed metal tip":
            continue
        texts = ["deformed metal tip", ph] if mode == "ADD" else [ph]
        s = score_texts(texts)
        eff = torch.where(neg_s > s, torch.zeros_like(s), s)
        v, top = eff.topk(100)
        keep = torchvision.ops.nms(boxes[top], v, 0.3)[:10]
        kept_idx = top[keep]
        kept_v = v[keep]
        kept_iou = ious[kept_idx]
        hits = [(r_k+1, round(float(kept_v[r_k]), 4), round(float(kept_iou[r_k]), 3), [int(x) for x in boxes[kept_idx[r_k]].tolist()])
                for r_k in range(len(kept_idx)) if float(kept_iou[r_k]) >= 0.30]
        if hits:
            print(f"  HIT! '{ph}': {hits[:2]}")
        else:
            best_k = int(torch.argmax(kept_iou))
            print(f"  miss  '{ph}': best kept IoU={float(kept_iou[best_k]):.3f} (rank {best_k+1}, sc={float(kept_v[best_k]):.4f})")
