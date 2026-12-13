"""The single bench run of rc1: train / dev / hold / bench (dev+hold), 5 orientations. Reporting only.
Run once. Refuses to run again if bench_rc1.json exists."""
import json, sys
from collections import Counter
from pathlib import Path
import ev, lab
from lab import so

HERE = Path(__file__).parent
OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else "bench_rc1.json")
assert not OUT.exists(), "bench already run once"
src = (HERE / (sys.argv[2] if len(sys.argv) > 2 else "script.py")).read_text(encoding="utf-8"); pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
classes = ev.light_set("train")[2]
fn = so.load_code(src, "my_filter")
groups = {"train": ("train",), "dev": ("dev",), "hold": ("hold",), "bench": ("dev", "hold")}
out = {g: {"per_orient": {}, "per_class": Counter()} for g in groups}
for o in lab.ORIENTS:
    rows = []
    for sname, name in (("train", "train" if o == "r0" else f"trainrot_{o}"), ("bench", f"bench_{o}")):
        folder, recs, _ = ev.light_set(name)
        found = so.apply_filter(fn, folder, recs, ev.cands_for(name, pt))
        rows += [(lab.part_of(sname, i), r, f) for i, (r, f) in enumerate(zip(recs, found))]
    for g, parts in groups.items():
        sel = [x for x in rows if x[0] in parts]
        s, pc, _ = so.evaluate([x[1] for x in sel], [x[2] for x in sel], classes)
        out[g]["per_orient"][o] = round(s, 4)
        for c, v in pc.items(): out[g]["per_class"][c] += v["f1"] / 5
    print(o, {g: out[g]["per_orient"][o] for g in groups}, flush=True)
for g in groups:
    out[g]["mean5"] = round(sum(out[g]["per_orient"].values()) / 5, 4)
    out[g]["per_class"] = {c: round(v, 3) for c, v in out[g]["per_class"].items()}
    print(g, "mean5", out[g]["mean5"])
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
