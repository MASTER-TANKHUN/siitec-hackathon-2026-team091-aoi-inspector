"""Type accuracy of template matching on practice pictures under contest_view."""
import sys, collections
from common import *
from aug import contest_view
from run_app import load_entry
import tmpl
_, ns = load_entry("entry")
pics = dict(practice())
OKS = {"front": ["05", "14", "16"], "back": ["02"], "irmod": ["08", "13"], "fc75": ["04", "11"]}

def sig_of(img, box=None):
    b = ns["find_board"](img, box)
    if b is None: return None, None
    crop, _ = ns["upright"](img, b[1])
    blue = ns["blue_mask"](cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)) > 0
    return tmpl.signature(crop, blue), b[1]

T = {}
for t, keys in OKS.items():
    sigs = [sig_of(pics[k])[0] for k in keys]; ref = sigs[0]; acc = [ref]
    for s in sigs[1:]:
        acc.append(max(tmpl.FLIPS.values(), key=lambda f: (f(s) * ref).mean())(s))
    m = np.mean(acc, 0); T[t] = np.vstack([tmpl._z(m[:tmpl.GH]), tmpl._z(m[tmpl.GH:])])
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
N = int(sys.argv[1]); conf = collections.Counter(); margins = []
o = owl()
for k, img in pics.items():
    for i in range(N):
        v = contest_view(img, rng, 1.0) if N > 1 or i else img
        d = [x for x in o.find(v, {"board": ["a blue circuit board", "a printed circuit board", "an electronic module"]}, threshold=0.15)]
        box = max(d, key=lambda x: x["score"])["box"] if d else None
        s, rect = sig_of(v, box)
        if s is None: conf[(TYPE[k], "none")] += 1; continue
        m = tmpl.match(s, T)
        conf[(TYPE[k], m[0][1])] += 1
        if m[0][1] != TYPE[k]:
            os.makedirs("tbad", exist_ok=True)
            cv2.imwrite(f"tbad/{k}_{i}_{m[0][1]}.jpg", cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        margins.append(m[0][0] - [x for x in m if x[1] != m[0][1]][0][0])
tot = sum(conf.values()); ok = sum(n for (a, b), n in conf.items() if a == b)
print(f"type acc {ok}/{tot}"); [print(" ", a, "->", b, n) for (a, b), n in sorted(conf.items()) if a != b]
print("margin p5 %.3f median %.3f" % (np.percentile(margins, 5), np.median(margins)))
