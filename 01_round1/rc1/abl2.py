"""Item 3 combos: switch off several blocks together. python -X utf8 abl2.py 1326,1404 [name]"""
import json, sys
from pathlib import Path
import ev
HERE = Path(__file__).parent
L = (HERE / "script.py").read_text(encoding="utf-8").split("\n")
pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
M = L[:]
for ln in map(int, sys.argv[1].split(",")):
    assert M[ln - 1].startswith("    if part == "); M[ln - 1] = "    if False and " + M[ln - 1][len("    if "):]
src = "\n".join(M)
out, _ = ev.evaluate(src, pt)
print(sys.argv[1], "train0", out["train"]["per_orient"]["r0"], "train5", out["train"]["mean5"], "dev5", out["dev"]["mean5"], flush=True)
(HERE / "variants_src" / f"abl_{sys.argv[1].replace(',', '_')}.py").write_text(src, encoding="utf-8")
