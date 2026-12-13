"""Train r0 candidates on XPU vs the cached (Colab-made) ones, then v9 score with XPU candidates."""
import sys, json, pickle, time
from pathlib import Path
R = Path(r"D:/siit hack")
sys.path.insert(0, str(R / "02_official/round1_official"))
import siitec_owl as so, re, types
src=open(R/'02_official/round1_official/siitec_ui.py',encoding='utf-8').read()
i=src.index('def parse_prompts'); j=src.index('\n\n\n',i)
ui=types.SimpleNamespace(); g={'re':re}; exec(src[i:j],g); ui.parse_prompts=g['parse_prompts']
top = R / "03_data/siitec_round1_train"
d = json.loads((top / "labels.json").read_text(encoding="utf-8"))
pt = (R / "01_submission/submit_v9/prompts.txt").read_text(encoding="utf-8")
prompts, errs = ui.parse_prompts(pt, d["classes"]); print("prompt errors", errs)
f = so.Finder(device="xpu"); t = time.time()
cache = f.embed_pictures(top / "images", d["images"], batch=4)
C = f.find(cache, d["images"], prompts); print("xpu embed+find", round(time.time() - t), "s")
old = pickle.load(open(R / "05_experiments/rc1/cand_cache/train_a1ae1b176d.pkl", "rb"))
n_same = sum(len(a) == len(b) for a, b in zip(C, old)); print("pictures with same candidate count", n_same, "/", len(C))
diffs = []
for a, b in zip(C, old):
    for x, y in zip(sorted(a, key=lambda z: (z["label"], -z["score"])), sorted(b, key=lambda z: (z["label"], -z["score"]))):
        if x["label"] == y["label"]:
            diffs.append((abs(x["score"] - y["score"]), max(abs(p - q) for p, q in zip(x["box"], y["box"]))))
print("max score diff", max(s for s, _ in diffs), "max box diff px", max(b for _, b in diffs))
fn = so.load_code((R / "01_submission/submit_v9/script.py").read_text(encoding="utf-8"), "my_filter")
for tag, cc in (("xpu", C), ("cached", old)):
    print(tag, "v9 train r0", round(so.evaluate(d["images"], so.apply_filter(fn, top / "images", d["images"], cc), d["classes"])[0], 4))
