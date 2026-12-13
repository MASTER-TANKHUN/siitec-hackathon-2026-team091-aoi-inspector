"""entry/ -> the same .json the app's "บันทึก" button writes (open it with "เปิด" in round2.ipynb).
Self-check: the file loads back, the script compiles and has the 4 functions."""
import json, sys, time
from pathlib import Path

entry = Path(sys.argv[1] if len(sys.argv) > 1 else "entry")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "siitec_round2_091.json")
data = {"round": 2, "team": "091 อะไรนะ", "prompts_text": (entry / "prompts.txt").read_text(encoding="utf-8"),
        "script": (entry / "script.py").read_text(encoding="utf-8"), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
back = json.loads(out.read_text(encoding="utf-8"))
ns = {}
exec(compile(back["script"], "<script>", "exec"), ns)
assert all(callable(ns.get(k)) for k in ("my_preprocess", "my_filter", "my_control", "my_draw"))
print(out, len(out.read_bytes()), "bytes OK")
