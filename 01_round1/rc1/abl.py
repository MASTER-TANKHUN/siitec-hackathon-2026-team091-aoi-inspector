"""Item 3: switch off one post-ranking rule block at a time; train5 + dev5 only. Appends to abl.jsonl.
python -X utf8 abl.py <comma list of 1-based line numbers>"""
import json, sys
from pathlib import Path
import ev
HERE = Path(__file__).parent
L = (HERE / "script.py").read_text(encoding="utf-8").split("\n")
pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
for ln in map(int, sys.argv[1].split(",")):
    M = L[:]; assert M[ln - 1].startswith("    if part == "), M[ln - 1]
    M[ln - 1] = "    if False and " + M[ln - 1][len("    if "):]
    out, _ = ev.evaluate("\n".join(M), pt)
    row = {"line": ln, "train0": out["train"]["per_orient"]["r0"], "train5": out["train"]["mean5"], "dev5": out["dev"]["mean5"],
           "dev_cls": out["dev"]["per_class"], "train_cls": out["train"]["per_class"]}
    print(json.dumps({k: row[k] for k in ("line", "train0", "train5", "dev5")}), flush=True)
    with open(HERE / "abl.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
