"""Pick each part's threshold on train data: minimise (#OK boards called NG) + W x (#NG boards called OK).
usage: python pick_t.py W f_train_raw.csv f_train_aug.csv f_practice_aug.csv"""
import sys, csv
import numpy as np
from run_app import load_entry
from thresh2 import PART, scores
_, ns = load_entry("entry")
W = float(sys.argv[1])
ok, ng = {}, {}
for path in sys.argv[2:]:
    for r in csv.DictReader(open(path)):
        if r["found"] != "True" or r.get("pred_type") != r["type"] or float(r["match"]) < ns["MATCH_MIN"]:
            continue
        for p, v in scores(r).items():
            miss = r["truth"] != "ok" and (r["type"] != "irmod" or p in PART.get(r["key"], [])) and \
                   (r["type"] != "back" or v < 0.75)          # back: only the chip that is actually missing
            if r["truth"] == "ok":
                ok.setdefault(p, []).append(v)
            elif miss:
                ng.setdefault(p, []).append(v)
for p in ok:
    o, n = np.array(ok[p]), np.array(ng.get(p, []))
    grid = np.round(np.arange(0.1, 1.0, 0.01), 2)
    cost = [((o < t).sum() + W * (n >= t).sum(), t) for t in grid]
    best = min(cost)[0]
    ts = [t for c, t in cost if c == best]
    t = round(float(np.median(ts)), 2)                     # middle of the best band = biggest margin both ways
    print(f'"{p}": {t:.2f},   # OK wrong {(o < t).sum()}/{len(o)}  NG wrong {(n >= t).sum()}/{len(n)}  best band {ts[0]:.2f}-{ts[-1]:.2f}  now {ns["T"][p]:.2f}')
