"""Slide figure: v8d part score per VisA-train board, OK vs part missing, dashed line = T in ENTRY/script.py.
usage: python -X utf8 plot.py train_v8d.csv out.png"""
import sys, csv, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "D:/siit hack/final_kit_2/round2_work")
from run_app import load_entry

_, ns = load_entry("D:/siit hack/final_kit_2/ENTRY")
T = ns["T"]
plt.rcParams["font.family"] = "Leelawadee UI"
# which IR part is missing in each VisA pcb3 NG picture (read by eye, same table as round2_work/fig_separation.py)
IRPART = {"043": ["led_black", "led_clear"], "044": ["led_clear"], "047": ["led_clear", "pot"],
          "048": ["led_black"], "050": ["led_black"], "052": ["pot"]}
by = collections.defaultdict(dict)
meta = {}
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    meta[r["key"]] = (r["type"], r["truth"], r["result"])
    if r["part"]:
        by[r["key"]][r["part"]] = float(r["score"])
PANELS = [("ตะแกรง (HC-SR04 หน้า)", "front", "grille", lambda s: min(s["grille_L"], s["grille_R"])),
          ("ชิป IC (HC-SR04 หลัง)", "back", "ic", lambda s: min(s["U1"], s["U2"], s["U3"])),
          ("trimpot (โมดูล IR)", "irmod", "pot", lambda s: s["pot"]),
          ("หลอด IR ใส (โมดูล IR)", "irmod", "led_clear", lambda s: s["led_clear"]),
          ("หลอด IR ดำ (โมดูล IR)", "irmod", "led_black", lambda s: s["led_black"]),
          ("ช่อง USB (FC-75)", "fc75", "usb", lambda s: s["usb"])]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), dpi=120)
rng = np.random.default_rng(0)
summary = []
for a, (title, typ, part, get) in zip(ax.ravel(), PANELS):
    ok, ng = [], []
    for k, s in by.items():
        t, truth, _ = meta[k]
        if t != typ or not s:
            continue
        if truth == "ok":
            ok.append(get(s))
        elif typ != "irmod" or part in IRPART.get(k.split("/")[1][:3], []):
            ng.append(get(s))
    thr = T[part]
    a.scatter(rng.uniform(-.25, .25, len(ok)), ok, s=7, c="#2e9e4f", alpha=.45, label=f"ชิ้นอยู่ครบ ({len(ok)})")
    a.scatter(1 + rng.uniform(-.25, .25, len(ng)), ng, s=26, c="#d93a3a", label=f"ชิ้นหาย ({len(ng)})")
    a.axhline(thr, ls="--", c="k", lw=1.2)
    a.text(1.45, thr, f" เกณฑ์ {thr:.2f}", va="bottom", ha="right", fontsize=10)
    a.set_xticks([0, 1], ["ครบ", "หาย"]); a.set_xlim(-.6, 1.6)
    a.set_title(title, fontsize=12); a.grid(axis="y", alpha=.3); a.legend(loc="lower left", fontsize=9)
    summary.append((part, len(ok), min(ok) if ok else None, sum(v < thr for v in ok), len(ng), max(ng) if ng else None,
                    sum(v >= thr for v in ng)))
fig.suptitle("v8d · ทุกจุด = บอร์ด 1 ภาพจาก VisA ชุด train · เส้นประ = เกณฑ์ T ในโค้ดที่ส่ง (คะแนนก่อนกฎตรวจซ้ำ, ไม่ใช้ OWLv2)",
             fontsize=12)
fig.tight_layout()
fig.savefig(sys.argv[2])
print("part  nOK  minOK  OK<thr  nNG  maxNG  NG>=thr")
for s in summary:
    print(" ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in s))
