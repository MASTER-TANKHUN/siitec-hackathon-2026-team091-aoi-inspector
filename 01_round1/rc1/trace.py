"""Trace one dev/train picture through _rank_owl_candidates: show at which line a target candidate
(label + IoU>=0.5 with the answer box) loses its pass score or disappears.

python -X utf8 trace.py <set: train|bench> <orient> <file> [label]
Refuses hold pictures.
"""
import re, sys
from pathlib import Path
sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
import lab
from lab import so, h
from ev import iou

HERE = Path(__file__).parent
sname, o, fname = sys.argv[1:4]
want = sys.argv[4] if len(sys.argv) > 4 else None
b = lab.bench(("train" if o == "r0" else f"trainrot_{o}") if sname == "train" else f"bench_{o}")
i = next(k for k, r in enumerate(b.records) if r["file"] == fname)
assert lab.part_of(sname, i) != "hold", "hold picture: not allowed"
rec = b.records[i]
pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
C = b.candidates(h.parse_prompts(pt, b.classes), )[i] if False else None
cands = b.candidates(h.parse_prompts(pt, b.classes))[i]

src = (HERE / (sys.argv[5] if len(sys.argv) > 5 else "script.py")).read_text(encoding="utf-8").split("\n")
s0 = next(k for k, l in enumerate(src) if l.startswith("def _rank_owl_candidates"))
s1 = next(k for k, l in enumerate(src) if l.startswith("def my_filter"))
loop_end = next(k for k in range(s0, s1) if src[k].startswith("    if part == \"metal_nut\" and best_flip_box"))
out = []
for k, l in enumerate(src):
    if loop_end <= k < s1 and re.match(r"^    (if|for|scored|final|return)\b", l):
        out.append(f"    _DBG({k + 1}, locals().get('scored'), locals().get('final'))")
    out.append(l)
code = "\n".join(out)

boxes = [a for a in rec["boxes"] if want is None or a["label"] == want]
log = []
def _DBG(line, scored, final):
    L = final if final is not None else scored
    if L is None: return
    for a in boxes:
        best = max(((d["score"], d["label"]) for d in L if d["label"] == a["label"] and iou(d["box"], a["box"]) >= 0.5), default=None)
        log.append((line, a["label"], best))
g = {"_DBG": _DBG}
exec(compile(code, "script", "exec"), g)
img = so.read_rgb(Path(b.folder) / fname)
res = g["my_filter"](img, [dict(d, box=list(d["box"])) for d in cands])
TH = g["THRESHOLD"]
prev = {}
for line, lbl, best in log:
    st = None if best is None else (round(best[0], 4), best[0] >= TH[lbl])
    if prev.get(lbl, "x") != st:
        print(f"line {line:5d} {lbl:20s} {st}")
        prev[lbl] = st
print("truth:", [(a["label"], [int(v) for v in a["box"]]) for a in rec["boxes"]])
print("output:", [(d["label"], round(d["score"], 4), [int(v) for v in d["box"]]) for d in res])
same = sorted([d for d in cands if want is None or d["label"] == want], key=lambda d: -d["score"])[:5]
print("top raw:", [(d["label"], round(d["score"], 4), [int(v) for v in d["box"]]) for d in same])
