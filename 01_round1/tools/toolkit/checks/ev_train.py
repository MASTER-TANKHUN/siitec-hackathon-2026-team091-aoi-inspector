"""Score a filter on round-1 train (5 orientations) from rc1 cand_cache. No bench/hold."""
import sys, json, pickle
from pathlib import Path
R = Path(r"D:/siit hack")
sys.path.insert(0, str(R / "02_official/round1_official")); import siitec_owl as so
import cv2, numpy as np
src = Path(sys.argv[1]).read_text(encoding="utf-8")
fn = so.load_code(src, "my_filter")
res = {}
for o in ("r0", "r90", "r180", "r270", "mirror"):
    name = "train" if o == "r0" else f"trainrot_{o}"
    top = R / "03_data" / f"siitec_round1_{name}"
    d = json.loads((top / "labels.json").read_text(encoding="utf-8"))
    C = pickle.load(open(R / f"05_experiments/rc1/cand_cache/{name}_a1ae1b176d.pkl", "rb"))
    found = so.apply_filter(fn, top / "images", d["images"], C)
    res[o] = round(so.evaluate(d["images"], found, d["classes"])[0], 4)
print("cv2", cv2.__version__, "numpy", np.__version__, Path(sys.argv[1]).parent.name, res, "mean5", round(sum(res.values()) / 5, 4))
