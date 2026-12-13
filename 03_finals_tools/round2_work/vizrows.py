"""Draw canonical views (zones + values) for VisA rows picked from a features CSV by a python condition on r."""
import sys, csv
from common import *
from run_app import load_entry
import visa
_, ns = load_entry("entry"); ns["print"] = lambda *a, **k: None
cond, out = sys.argv[1], sys.argv[2]
R = [r for r in csv.DictReader(open(sys.argv[3] if len(sys.argv) > 3 else "f_train_raw.csv")) if eval(cond)][:9]
keys = {r["key"] for r in R}; tiles = []
for key, t, cls, img in visa.items("train"):
    if key not in keys: continue
    rect = ns["find_board"](img)
    crop, _ = ns["upright"](img, rect); sc, kind, fl = ns["which_board"](crop)
    z = ns["Zones"](img, rect, fl); v = z.img.copy()
    for part, zone in ns["ZONES"].get(kind, {}).items():
        ys, xs = z.zone(*zone); cv2.rectangle(v, (xs.start, ys.start), (xs.stop, ys.stop), (0, 255, 0), 2)
    f = ns["measure"](img)
    ms = " ".join(f"{k[2:]}={v_:.2f}" for k, v_ in f.items() if k.startswith("m_"))
    cv2.putText(v, f"{key} {kind} {fl} {sc:.2f}", (5, 16), 0, 0.5, (255, 255, 0), 1)
    cv2.putText(v, ms, (5, 34), 0, 0.45, (255, 255, 0), 1)
    tiles.append(cv2.resize(v, (480, int(480 * v.shape[0] / v.shape[1]))))
h = max(x.shape[0] for x in tiles); tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
cv2.imwrite(out, cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), cv2.COLOR_RGB2BGR))
print(len(tiles))
