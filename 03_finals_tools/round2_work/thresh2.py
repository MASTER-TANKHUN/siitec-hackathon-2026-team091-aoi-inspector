"""Final per-part scores (the entry's own part_scores) on train CSVs -> OK/NG gap and a suggested threshold.
usage: python thresh2.py f_train_raw.csv f_train_aug.csv f_practice_aug.csv"""
import sys, csv
import numpy as np
from run_app import load_entry

_, ns = load_entry("entry")
PART = {"pcb3/043.JPG": ["led_black", "led_clear"], "pcb3/044.JPG": ["led_clear"], "pcb3/047.JPG": ["led_clear", "pot"],
        "pcb3/048.JPG": ["led_black"], "pcb3/050.JPG": ["led_black"], "pcb3/052.JPG": ["pot"], "03": ["led_black"], "20": ["pot"]}
NUM = ("m_", "tex", "bright", "led_", "pot", "usb", "ic")


def scores(r):
    f = {k: float(v) for k, v in r.items() if k.startswith(NUM) and v not in ("", None)}
    return ns["part_scores"](f, r["type"])


allok, allng = {}, {}
for path in (sys.argv[1:] if __name__ == "__main__" else []):
    R = [r for r in csv.DictReader(open(path)) if r["found"] == "True" and r.get("pred_type") == r["type"]
         and float(r["match"]) >= ns["MATCH_MIN"]]
    print(f"\n=== {path}: {len(R)} rows (right type, match >= MATCH_MIN)")
    for t in ("front", "back", "irmod", "fc75"):
        rows = [r for r in R if r["type"] == t]
        S = [(r, scores(r)) for r in rows]
        for p in (S[0][1] if S else {}):
            ok = np.array([s[p] for r, s in S if r["truth"] == "ok"])
            ng = np.array([s[p] for r, s in S if r["truth"] != "ok" and (t != "irmod" or p in PART.get(r["key"], []))])
            allok.setdefault(p, []).extend(ok); allng.setdefault(p, []).extend(ng)
            hi = ng.max() if len(ng) else np.nan
            print(f"{t:6s} {p:9s} OK n={len(ok):4d} min {ok.min():6.3f} p0.5 {np.percentile(ok, 0.5):6.3f} p1 {np.percentile(ok, 1):6.3f} med {np.median(ok):6.3f}"
                  f" | NG n={len(ng):3d} max {hi:6.3f} | T now {ns['T'][p]:.2f} | OK below T {(ok < ns['T'][p]).sum()} NG above T {(ng >= ns['T'][p]).sum() if len(ng) else 0}")
if __name__ == "__main__":
    print("\n=== all files together: suggested T = midpoint of (OK p0.5, NG max)")
for p in allok:
    ok, ng = np.array(allok[p]), np.array(allng[p])
    lo, hi = np.percentile(ok, 0.5), ng.max() if len(ng) else np.nan
    print(f"{p:9s} OK p0.5 {lo:6.3f} NG max {hi:6.3f} -> {'gap' if lo > hi else 'OVERLAP'} mid {(lo + hi) / 2:6.3f} | now {ns['T'][p]:.2f}")
