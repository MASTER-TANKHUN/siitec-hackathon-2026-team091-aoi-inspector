"""Slide figure: what the entry does, step by step, on one printed-card-under-webcam view of a practice picture.
usage: python fig_pipeline.py KEY out.png [seed]"""
import sys
from common import *
from aug import contest_view
from run_app import load_entry
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Leelawadee UI"
key, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 11
prompts, ns = load_entry("entry")
ns["print"] = lambda *a, **k: None
img = contest_view(dict(practice())[key], np.random.default_rng(seed), 1.0)

# 1 camera + OWLv2 board box
dets = owl().find(img, prompts, prompts.negatives, threshold=0.05)
best = max([d for d in dets if d["label"] == "board"], key=lambda d: d["score"])
a = img.copy()
x1, y1, x2, y2 = map(int, best["box"])
cv2.rectangle(a, (x1, y1), (x2, y2), (255, 140, 0), 3)
# 2 blue board inside the paper card
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
blue = ns["blue_mask"](hsv)
photo = ns["photo_region"](hsv, blue)
b = (img * 0.35).astype(np.uint8)
if photo is not None:
    b[photo > 0] = (img[photo > 0] * 0.7).astype(np.uint8)
b[blue > 0] = (0, 200, 255)
rect = ns["find_board"](img, best["box"])
cv2.drawContours(b, [np.int32(cv2.boxPoints(rect))], -1, (255, 255, 0), 3)
# 3 upright + template match
crop, _ = ns["upright"](img, rect)
sc, kind, flip = ns["which_board"](crop)
z = ns["Zones"](img, rect, flip)
c = z.img.copy()
f = ns["measure"](img, best["box"])
kind2, res, why = ns["decide"](f)
COL = {True: (0, 200, 0), False: (255, 40, 40)}
sc_parts = ns["part_scores"](f, kind)
for part, zone in ns["ZONES"][kind].items():
    ys, xs = z.zone(*zone)
    key = {"grille_L": "grille", "grille_R": "grille"}.get(part, part)
    v = sc_parts[key]
    if key == "grille":                                   # show each disc's own score
        i = 0 if part.endswith("L") else 1
        v = max(f["m_" + part], f["tex"][i] / 10) - 1.5 * max(0.0, f["bright"][i] - 1.2)
    good = v >= ns["T"][key]
    cv2.rectangle(c, (xs.start, ys.start), (xs.stop, ys.stop), COL[bool(good)], 3)
    cv2.putText(c, f"{key} {v:.2f}", (xs.start, max(14, ys.start - 5)), 0, 0.5, COL[bool(good)], 2)
ref = ns["REFS"][kind][:ns["GH"]]
ref = cv2.resize(((ref - ref.min()) / (ref.max() - ref.min()) * 255).astype(np.uint8), (320, 120), interpolation=cv2.INTER_NEAREST)

fig, ax = plt.subplots(1, 4, figsize=(20, 5.2), dpi=110, gridspec_kw={"width_ratios": [1.33, 1.33, 1.1, 1.6]})
ax[0].imshow(a); ax[0].set_title(f"1) กล้อง › AI (OWLv2) หากรอบ \"บอร์ด\"  คะแนน {best['score']:.2f}", fontsize=12)
ax[1].imshow(b); ax[1].set_title("2) OpenCV หาพื้นสีฟ้าของบอร์ดในการ์ดกระดาษ", fontsize=12)
ax[2].imshow(ref, cmap="gray"); ax[2].set_title(f"3) เทียบ golden board 4 แบบ × 4 ทิศ\n› {ns['NAME'][kind]} (เหมือน {sc:.2f}, พลิก {flip})", fontsize=12)
ax[3].imshow(c); ax[3].set_title(f"4) ตรวจทีละชิ้นตามตำแหน่ง › {res.upper()}", fontsize=12)
for x in ax:
    x.axis("off")
fig.suptitle("ทีม 091 อะไรนะ · กล้อง › AI › ตรวจแบบ AOI › ไฟ Arduino", fontsize=15, weight="bold")
fig.tight_layout()
fig.savefig(out)
print(out, kind, res, why)
