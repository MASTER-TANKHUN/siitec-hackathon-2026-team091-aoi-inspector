"""Time the OWLv2 vision pass on CPU with N threads (estimate for a laptop without NVIDIA)."""
import sys, time, torch
sys.path.insert(0, ".")
import kit
so = kit.import_official()
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
torch.set_num_threads(n)
f = so.Finder(device="cpu")
import json
from pathlib import Path
top = Path("ws_test/sets/r0"); recs = json.loads((top / "labels.json").read_text(encoding="utf-8"))["images"][:8]
f.embed_pictures(top / "images", recs[:2], batch=2)          # warm-up
t = time.time(); f.embed_pictures(top / "images", recs, batch=4); dt = (time.time() - t) / len(recs)
print(f"threads {n}: {dt:.2f} s/picture -> 178 pictures x5 orientations ~ {dt * 890 / 60:.0f} min")
