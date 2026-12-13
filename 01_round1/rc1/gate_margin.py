"""img_score of the normal gate on train + dev (r0 and r90), split by defect/good. No hold."""
import sys, numpy as np
from pathlib import Path
import ev, lab
from lab import so
g = {}; exec(open("script.py", encoding="utf-8").read(), g)
for o in ("r0", "r90"):
    for sname, name in (("train", "train" if o == "r0" else f"trainrot_{o}"), ("bench", f"bench_{o}")):
        folder, recs, _ = ev.light_set(name)
        for i, r in enumerate(recs):
            if lab.part_of(sname, i) == "hold" or r["category"] == "metal_nut": continue
            img = so.read_rgb(Path(folder) / r["file"])
            info = g["_bottle_info"](img) if r["category"] == "bottle" else g["_hazel_info"](img)
            lbl = sorted({a["label"] for a in r["boxes"]}) or ["good"]
            print(o, sname, r["category"], lbl[0], round(info["img_score"], 1), round(info.get("frangi_p995", -1), 1), flush=True)
