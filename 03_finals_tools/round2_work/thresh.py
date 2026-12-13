"""Per board type: decision features of OK vs missing-part boards -> where to put each threshold.
usage: python thresh.py f_train_raw.csv f_train_aug.csv ..."""
import sys, csv
import numpy as np

PART = {  # which feature must fall when that VisA/practice picture is NG (irmod has 3 different parts)
    "pcb3/043.JPG": ["led_black", "led_clear"], "pcb3/044.JPG": ["led_clear"], "pcb3/047.JPG": ["led_clear", "pot"],
    "pcb3/048.JPG": ["led_black"], "pcb3/050.JPG": ["led_black"], "pcb3/052.JPG": ["pot"],
    "03": ["led_black"], "20": ["pot"]}


def grille(r):
    sc = [float(r[f"tex{i}"]) - 20 * max(0.0, float(r[f"bright{i}"]) - 1.25) for i in (0, 1)]
    return min(sc)


def col(k):
    return lambda r: float(r[k])


def mn(*ks):
    return lambda r: min(float(r[k]) for k in ks)


FEATS = {"front": {"grille": grille, "m_grille": mn("m_grille_L", "m_grille_R")},
         "back": {"ic": col("ic_min"), "m_ic": mn("m_U1", "m_U2", "m_U3")},
         "irmod": {"pot": col("pot"), "led_black": col("led_black"), "led_clear": col("led_clear"),
                   "m_pot": col("m_pot"), "m_led_black": col("m_led_black"), "m_led_clear": col("m_led_clear")},
         "fc75": {"usb": col("usb"), "m_usb": col("m_usb")}}

for path in sys.argv[1:]:
    R = [r for r in csv.DictReader(open(path)) if r["found"] == "True" and r.get("pred_type") == r["type"]]
    print(f"\n=== {path}: {len(R)} rows with the right board type")
    for t, feats in FEATS.items():
        rows = [r for r in R if r["type"] == t]
        for name, fn in feats.items():
            ok = np.array([fn(r) for r in rows if r["truth"] == "ok"])
            ng = [(r["key"], fn(r)) for r in rows if r["truth"] != "ok" and (t != "irmod" or name.replace("m_", "") in PART.get(r["key"], []))]
            if not len(ok):
                continue
            ngv = np.array([v for _, v in ng]) if ng else np.array([np.nan])
            lo, hi = np.percentile(ok, 1), np.nanmax(ngv)
            print(f"{t:6s} {name:9s} OK n={len(ok):4d} min {ok.min():7.3f} p1 {lo:7.3f} p5 {np.percentile(ok, 5):7.3f} med {np.median(ok):7.3f} | "
                  f"NG n={len(ng):2d} max {hi:7.3f} med {np.nanmedian(ngv):7.3f} | gap {'YES' if lo > hi else 'no '} mid {(lo + hi) / 2:7.3f}")
