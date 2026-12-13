"""Mathematical diagnostic on train_0171's 266 patch boxes with IoU>=0.30 vs patch 579 (the tight tip box).
Checks:
  1. Top objectness (shift/scale) and base scores among the 266 IoU>=0.30 patches.
  2. Whether ANY broad holistic 'deformed/bent/damaged/dented metal ...' prompt gives BOTH high bent F1
     on train0/dev0 AND scores an IoU>=0.30 patch above patch 579 on train_0171.
"""
import sys
from pathlib import Path
import torch, torchvision

sys.path.insert(0, r"D:\_siit_hack2026\round1_work")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
import harness as h, lab
from mass_p10 import TR, DEV, so, CLASSES

b = TR
F = b.finder
i171 = [k for k, r in enumerate(b.records) if r["file"] == "train_0171.jpg"][0]
gt = b.records[i171]["boxes"][0]["box"]
boxes = b.cache["boxes"][i171].float()
emb = b.cache["emb"][i171].float()
shift = b.cache["shift"][i171].float()
scale = b.cache["scale"][i171].float()

ious = torchvision.ops.box_iou(boxes, torch.tensor([gt], dtype=boxes.dtype, device=boxes.device))[:, 0]
ok = torch.nonzero(ious >= 0.30)[:, 0]

# Compute score under a broad set of metal-defect texts and check max shift among ok patches
q_tip = F.text(["deformed metal tip"])[0].float()
q_bent = F.text(["bent metal"])[0].float()
q_dmg = F.text(["damaged metal"])[0].float()
q_nut = F.text(["a metal nut"])[0].float()

def sc_q(q):
    return ((emb @ q + shift) * scale).sigmoid()

s_tip = sc_q(q_tip)
s_bent = sc_q(q_bent)
s_dmg = sc_q(q_dmg)
s_nut = sc_q(q_nut)

# Top 10 ok patches sorted by max(s_tip, s_bent, s_dmg, s_nut)
comb = torch.maximum(torch.maximum(s_tip, s_bent), torch.maximum(s_dmg, s_nut))
top_ok = ok[torch.argsort(comb[ok], descending=True)[:12]]

print(f"patch 579 (suppressor, IoU=0.237): shift={float(shift[579]):.3f} scale={float(scale[579]):.2f} tip={float(s_tip[579]):.4f} bent={float(s_bent[579]):.4f} dmg={float(s_dmg[579]):.4f} nut={float(s_nut[579]):.4f}")
print("\nTop 12 IoU>=0.30 patches on train_0171:")
for idx in top_ok:
    idx = int(idx)
    ov579 = float(torchvision.ops.box_iou(boxes[[idx]], boxes[[579]])[0, 0])
    # Also compute cosine similarity between emb[idx] and emb[579]!
    cos579 = float(emb[idx] @ emb[579])
    bx = [int(x) for x in boxes[idx].tolist()]
    print(f"  p={idx:4d} IoU={float(ious[idx]):.3f} ov579={ov579:.2f} cos579={cos579:.3f} shift={float(shift[idx]):.3f} scale={float(scale[idx]):.2f} | tip={float(s_tip[idx]):.4f} bent={float(s_bent[idx]):.4f} dmg={float(s_dmg[idx]):.4f} nut={float(s_nut[idx]):.4f} box={bx}")

# Also check: what is the MAXIMUM possible logit advantage (emb[p] - emb[579]) @ q (over unit sphere ||q||=1)?
# Wait: for p to beat 579 in score, we need (emb[p]@q + shift[p])*scale[p] > (emb[579]@q + shift[579])*scale[579]
# Note actual text embeddings in OWLv2 lie in a narrow cone (cos ~ 0.1-0.4 with image patches).
# Let's check for the best IoU>=0.30 patch with ov579>0.3 vs ov579<=0.3!
non_ov = [int(idx) for idx in ok if float(torchvision.ops.box_iou(boxes[[int(idx)]], boxes[[579]])[0, 0]) <= 0.30]
print(f"\nPatches with IoU>=0.30 AND ov579<=0.30 (NOT suppressed by patch 579!): count={len(non_ov)}")
non_ov_t = torch.tensor(non_ov, device=boxes.device)
if len(non_ov):
    for idx in non_ov_t[torch.argsort(comb[non_ov_t], descending=True)[:8]]:
        idx = int(idx)
        bx = [int(x) for x in boxes[idx].tolist()]
        print(f"  NON-OV p={idx:4d} IoU={float(ious[idx]):.3f} shift={float(shift[idx]):.3f} scale={float(scale[idx]):.2f} | tip={float(s_tip[idx]):.4f} bent={float(s_bent[idx]):.4f} dmg={float(s_dmg[idx]):.4f} nut={float(s_nut[idx]):.4f} box={bx}")
