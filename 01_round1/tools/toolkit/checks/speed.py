import sys, time, json, os
from pathlib import Path
sys.path.insert(0, sys.argv[2]); import siitec_owl as so
import torch
dev = sys.argv[1]
if dev == "cpu": torch.set_num_threads(os.cpu_count())
top = Path(sys.argv[3]); recs = json.loads((top / "labels.json").read_text(encoding="utf-8"))["images"]
t0 = time.time(); f = so.Finder(device=dev); print(dev, "load", round(time.time()-t0,1), "s", "dtype", f.dtype)
f.embed_pictures(top / "images", recs[:2], batch=1)
def sync():
    if dev == "xpu": torch.xpu.synchronize()
for b in (1, 4):
    sync(); t = time.time(); f.embed_pictures(top / "images", recs[2:18], batch=b); sync()
    dt = (time.time() - t) / 16
    print(f"{dev} batch {b}: {dt:.2f} s/pic -> 178x5 = {dt*890/60:.1f} min")
