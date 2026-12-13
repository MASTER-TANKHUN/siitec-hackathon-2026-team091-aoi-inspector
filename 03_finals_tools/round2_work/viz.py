"""Canonical (template-way-up) view of augmented practice pictures with a mask painted: python viz.py key mask n out.jpg"""
import sys
from common import *
from aug import contest_view
from run_app import load_entry
_, ns = load_entry("entry")
key, mask, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
img0 = dict(practice())[key]; rng = np.random.default_rng(5); tiles = []
for i in range(n):
    img = contest_view(img0, rng, 1.0) if i else img0
    r = ns["find_board"](img)
    c, _ = ns["upright"](img, r); sc, t, fl = ns["which_board"](c)
    z = ns["Zones"](img, r, fl); v = z.img.copy()
    if mask: v[getattr(z, mask)()] = (255, 0, 255)
    f = ns["measure"](img)
    ms = " ".join(f"{k[2:]}={v:.2f}" for k, v in f.items() if k.startswith("m_"))
    cv2.putText(v, f"{t} {fl} {sc:.2f} {ms}", (5, 18), 0, 0.45, (255, 255, 0), 1)
    for part, zone in ns["ZONES"].get(t, {}).items():
        ys, xs = z.zone(*zone); cv2.rectangle(v, (xs.start, ys.start), (xs.stop, ys.stop), (0, 255, 0), 2)
    tiles.append(cv2.resize(v, (480, int(480 * v.shape[0] / v.shape[1]))))
h = max(x.shape[0] for x in tiles); tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
cv2.imwrite(out, cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), cv2.COLOR_RGB2BGR))
