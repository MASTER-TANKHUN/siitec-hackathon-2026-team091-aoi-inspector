"""Resumable: skips (class, mult) already in scan_th.jsonl. Optional 2nd arg = comma list of classes.
Scan each class THRESHOLD over x0.70..x1.30 on train5+dev5 of its own part (no hold).
Objective = (train5 + dev5) / 2 of the part's mean-class F1. Logs every point to scan_th.jsonl."""
import json, re, sys, time
from pathlib import Path
import ev

HERE = Path(__file__).parent
base = (HERE / sys.argv[1]).read_text(encoding="utf-8")
pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
MULT = [0.70, 0.85, 1.0, 1.15, 1.30]
LOG = HERE / "scan_th.jsonl"
done = {(r["cls"], r["mult"]) for r in map(json.loads, open(LOG, encoding="utf-8"))} if LOG.exists() else set()
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
th = dict(re.findall(r'^    "([a-z_]+)":\s+([0-9.]+),', base.split("MIN_SIZE")[0], re.M))
for cls, v in th.items():
    if only and cls not in only: continue
    part = "metal_nut" if cls.startswith("metal_nut") else cls.split("_")[0]
    line = re.search(rf'^    "{cls}":\s+[0-9.]+,', base, re.M).group(0)
    for m in MULT:
        if (cls, m) in done: continue
        val = round(float(v) * m, 4)
        src = base.replace(line, f'    "{cls}": {val},')
        t = time.time()
        out, _ = ev.evaluate(src, pt, part=part)
        row = {"cls": cls, "mult": m, "val": val, "train5": out["train"]["mean5"], "dev5": out["dev"]["mean5"],
               "train0": out["train"]["per_orient"]["r0"],
               "cls_train5": out["train"]["per_class"][cls], "cls_dev5": out["dev"]["per_class"][cls]}
        row["obj"] = round((row["train5"] + row["dev5"]) / 2, 4)
        print(json.dumps(row), f"{time.time() - t:.0f}s", flush=True)
        with open(HERE / "scan_th.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
