import sys, json
from unittest import mock
for m in ("ipywidgets","IPython","IPython.display"): sys.modules[m]=mock.MagicMock()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "round2_work"))
import cv2, run_app
N=str(Path(__file__).resolve().parents[1] / "scratch" / "owl_cache")+"/"
idx=json.load(open(N+"index.json",encoding="utf8"))
recs=[r for r in idx["splits"] if r["key"]=="20" and r["split"] in("white_light_mono","harsh_suite")]
for ent in sys.argv[1:]:
    _,ns=run_app.load_entry(ent); ns["print"]=lambda *a,**k:None
    print("==",ent[-25:])
    for r in recs:
        for k in ("history",): ns[k]=[]
        for k in ("_last_good","_prev_thumb"): 
            if k in ns: ns[k]=None
        im=cv2.cvtColor(cv2.imread(N+"imgs/"+r["img"]),cv2.COLOR_BGR2RGB)
        ns["my_preprocess"](im); f=ns["my_filter"](im,[dict(d,box=list(d["box"])) for d in r["dets_sp"]])
        c=list(ns["my_control"](f,{}) or [])
        print(f'{r["split"][:6]} {r["colour"]:13s} {run_app.verdict(c):7s}', f[0].get("why","")[:60] if f else "no board")
