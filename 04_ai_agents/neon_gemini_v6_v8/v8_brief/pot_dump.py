import sys, json
from unittest import mock
for m in ("ipywidgets","IPython","IPython.display"): sys.modules[m]=mock.MagicMock()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "round2_work"))
import cv2, run_app
N=str(Path(__file__).resolve().parents[1] / "scratch" / "owl_cache")+"/"
idx=json.load(open(N+"index.json",encoding="utf8"))
_,ns=run_app.load_entry(sys.argv[1]); ns["print"]=lambda *a,**k:None
orig=ns["irmod_features"]; box={}
def hook(z,*a,**k):
    r=orig(z,*a,**k); box["r"]=r; return r
ns["irmod_features"]=hook
recs=[r for r in idx["splits"] if r["split"] in("white_light_mono","harsh_suite") and r["key"] in("20","13","08")]
for r in recs:
    box.clear()
    im=cv2.cvtColor(cv2.imread(N+"imgs/"+r["img"]),cv2.COLOR_BGR2RGB)
    ns["my_preprocess"](im); f=ns["my_filter"](im,[dict(d,box=list(d["box"])) for d in r["dets_sp"]])
    v=run_app.verdict(list(ns["my_control"](f,{}) or []))
    q=box.get("r",{})
    print(f'{r["key"]} {r["truth"]:3s} {r["colour"]:13s} -> {v:5s} pot_lb={q.get("pot_lb",float("nan")):.2f} pot_mono={q.get("pot_mono",float("nan")):.2f}  {f[0].get("why","")[:40] if f else ""}')
