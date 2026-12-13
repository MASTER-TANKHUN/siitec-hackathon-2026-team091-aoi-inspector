"""Build one template per board type from the practice OK pictures (aligned to the first, then averaged)."""
from common import *
from run_app import load_entry
import tmpl
_, ns = load_entry("entry")
OKS = {"front": ["05", "14", "16"], "back": ["02"], "irmod": ["08", "13"], "fc75": ["04", "11"]}
pics = dict(practice())
T = {}
for t, keys in OKS.items():
    sigs = [tmpl.signature(ns["upright"](pics[k], ns["find_board"](pics[k])[1])[0]) for k in keys]
    ref = sigs[0]; acc = [ref]
    for s in sigs[1:]:
        best = max(tmpl.FLIPS.items(), key=lambda kv: (kv[1](s) * ref).mean())
        acc.append(best[1](s))
    m = np.mean(acc, 0); T[t] = (m - m.mean()) / m.std()
    print(f'    "{t}": "{tmpl.encode(T[t])}",')
# self-check on all practice pictures
D = {t: tmpl.decode(tmpl.encode(v)) for t, v in T.items()}
for k, img in pics.items():
    m = tmpl.match(tmpl.signature(ns["upright"](img, ns["find_board"](img)[1])[0]), D)
    print(k, TYPE[k], m[0][1], m[0][2], round(m[0][0], 3), "next", [(x[1], round(x[0], 3)) for x in m if x[1] != m[0][1]][:1])
