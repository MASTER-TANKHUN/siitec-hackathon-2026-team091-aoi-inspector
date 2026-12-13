"""Templates per board type = mean of VisA-train normal boards, all turned to the practice OK picture's way up.
Prints the TEMPLATES block for script.py and saves canonical mean pictures to look at."""
import sys
from common import *
from run_app import load_entry
import tmpl, visa
_, ns = load_entry("entry")
REF = {"front": "05", "back": "02", "irmod": "08", "fc75": "04"}
pics = dict(practice())

def sig_and_crop(img):
    crop, _ = ns["upright"](img, ns["find_board"](img))
    return ns["signature"](crop), crop

ref = {t: sig_and_crop(pics[k])[0] for t, k in REF.items()}
acc = {t: [r] for t, r in ref.items()}
crops = {t: [] for t in ref}
n = {t: 0 for t in ref}
for key, t, cls, img in visa.items("train"):
    if cls != "ok" or n[t] >= 60: continue
    n[t] += 1
    s, crop = sig_and_crop(img)
    fn = max(tmpl.FLIPS, key=lambda f: (tmpl.FLIPS[f](s[:tmpl.GH]) * ref[t][:tmpl.GH]).mean())
    acc[t].append(np.vstack([tmpl.FLIPS[fn](s[:tmpl.GH]), tmpl.FLIPS[fn](s[tmpl.GH:])]))
    c = cv2.resize(crop, (400, int(400 * 0.45 if t != "fc75" else 400 * 0.77)))
    crops[t].append(tmpl.FLIPS[fn](c))
print("TEMPLATES = {   # บอร์ดมาตรฐาน (golden board) ของแต่ละแบบ = ค่าเฉลี่ย golden board")
for t in ref:
    m = np.mean(acc[t], 0)
    m = np.vstack([tmpl._z(m[:tmpl.GH]), tmpl._z(m[tmpl.GH:])])
    print(f'    "{t}": "{tmpl.encode(m)}",')
print("}")
cv2.imwrite(sys.argv[1], cv2.cvtColor(np.vstack([cv2.resize(np.mean(crops[t], 0).astype(np.uint8), (400, 180)) for t in ref]), cv2.COLOR_RGB2BGR))
