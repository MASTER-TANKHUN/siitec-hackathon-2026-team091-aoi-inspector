"""v8d part scores on VisA train (75% split, seed 0) — OK boards vs boards with the part missing.
No OWLv2: detections = one 'board' box covering the whole cropped picture (VisA crops are board-centred).
Scores captured from decide() = the number compared against T (before re-check rules).
usage: python -X utf8 sep.py <entry_dir> <out.csv>"""
import sys, csv, time
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
sys.path.insert(0, "D:/siit hack/final_kit_2/round2_work")
import visa, run_app

_, ns = run_app.load_entry(sys.argv[1])
ns["print"] = lambda *a, **k: None
cap = {}
orig = ns["decide"]
def hook(f):
    r = orig(f)
    cap["sc"], cap["per"] = part_sc = ns["part_scores"](f, f["type"])
    cap["ct"] = f.get("color_trust", 1.0)
    return r
ns["decide"] = hook
rows, t0 = [], time.time()
for i, (key, typ, truth, img) in enumerate(visa.items("train")):
    cap.clear()
    h, w = img.shape[:2]
    found = ns["my_filter"](img, [{"label": "board", "score": 0.5, "box": [0, 0, w, h]}])
    res = found[0]["result"] if found else "noboard"
    base = {"key": key, "type": typ, "truth": truth, "result": res, "ct": cap.get("ct", "")}
    for p, v in (cap.get("per") or {}).items():
        rows.append(dict(base, part=p, score=round(float(v), 4)))
    if not cap:
        rows.append(dict(base, part="", score=""))
    if i % 200 == 0:
        print(i, key, res, f"{time.time() - t0:.0f}s", flush=True)
with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=["key", "type", "truth", "result", "ct", "part", "score"])
    wr.writeheader(); wr.writerows(rows)
print("done", len(rows), f"{time.time() - t0:.0f}s")
