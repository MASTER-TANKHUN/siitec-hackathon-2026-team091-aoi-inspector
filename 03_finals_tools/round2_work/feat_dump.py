"""Print measure()/decide() of the entry for the practice pictures (history reset per picture)."""
import sys
from common import *
from run_app import load_entry, run_one, verdict
prompts, ns = load_entry(sys.argv[1] if len(sys.argv) > 1 else "entry")
ok = 0
for k, img in practice():
    ns["history"] = []
    found, cmds = run_one(prompts, ns, img)
    f = ns["measure"](img, found[0]["box"] if found else None)
    v = verdict(cmds); ok += v == TRUTH[k]
    print(k, TYPE[k].ljust(6), TRUTH[k].ljust(6), (found[0]["type"] if found else "-").ljust(6), v.ljust(6), "  " if v == TRUTH[k] else "XX",
          " ".join(f"{a}={b:.3f}" for a, b in f.items() if isinstance(b, float)), "disc", [round(x, 1) for x in f["disc"]])
print(f"practice {ok}/20")
