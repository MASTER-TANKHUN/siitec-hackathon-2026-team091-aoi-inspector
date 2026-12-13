import sys
from common import *
from run_app import load_entry
_, ns = load_entry("entry")
for k, img in practice():
    b = ns["find_board"](img); hull, rect = b
    ext, hh = ns["upright"](img, rect, pad=0.25)
    L = ns["L"]; P = int(0.25 * L); E = ext.astype(np.float32)
    top, bot = int(P), int(P + hh)
    band = np.concatenate([E[:top - 5, P:-P].reshape(-1, 3), E[bot + 5:, P:-P].reshape(-1, 3)])
    bg = np.median(band, 0)
    def frac(x): return float((np.linalg.norm(x - bg, axis=2) > 45).mean())
    ends = [frac(E[top:bot, :P - 3]), frac(E[top:bot, -P + 3:])]
    sides = [frac(E[:top - 3, P:-P]), frac(E[bot + 3:, P:-P])]
    print(k, TYPE[k].ljust(6), TRUTH[k].ljust(6), "ends", [round(e, 3) for e in sorted(ends)], "sides", [round(e, 3) for e in sorted(sides)])
