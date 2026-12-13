"""Slide figure: every board's value for each part check, OK vs part missing, with the threshold line.
usage: python fig_separation.py out.png f_test_raw.csv f_test_aug.csv ...   (thresholds read from entry/script.py T)"""
import sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_app import load_entry

plt.rcParams["font.family"] = "Leelawadee UI"
_, ns = load_entry("entry")
T = ns["T"]
PART = {"pcb3/043.JPG": ["led_black", "led_clear"], "pcb3/044.JPG": ["led_clear"], "pcb3/047.JPG": ["led_clear", "pot"],
        "pcb3/048.JPG": ["led_black"], "pcb3/050.JPG": ["led_black"], "pcb3/052.JPG": ["pot"], "03": ["led_black"], "20": ["pot"]}
CHECKS = [  # (title, board type, score name in part_scores, part for irmod)
    ("ตะแกรง\n(HC-SR04 หน้า)", "front", "grille", None),
    ("ชิป U3\n(HC-SR04 หลัง)", "back", "U3", None),
    ("ชิป U2\n(HC-SR04 หลัง)", "back", "U2", None),
    ("ชิป U1\n(HC-SR04 หลัง)", "back", "U1", None),
    ("trimpot\n(โมดูล IR)", "irmod", "pot", "pot"),
    ("หลอดใส\n(โมดูล IR)", "irmod", "led_clear", "led_clear"),
    ("หลอดดำ\n(โมดูล IR)", "irmod", "led_black", "led_black"),
    ("ช่อง USB\n(FC-75)", "fc75", "usb", None),
]
rows = []
for path in sys.argv[2:]:
    for r in csv.DictReader(open(path)):
        if r["found"] == "True" and r.get("pred_type") == r["type"]:
            r["_src"] = path
            rows.append(r)
fig, ax = plt.subplots(2, 4, figsize=(16, 9), dpi=120)
ax = ax.ravel()
rng = np.random.default_rng(0)
for a, (title, t, name, part) in zip(ax, CHECKS):
    ok, ng = [], []
    for r in rows:
        if r["type"] != t:
            continue
        if float(r["match"]) < ns["MATCH_MIN"]:
            continue
        v = ns["part_scores"]({k: float(x) for k, x in r.items() if k.startswith(("m_", "tex", "bright", "led_", "pot", "usb", "ic")) and x not in ("", None)}, t)[name]
        if r["truth"] == "ok":
            ok.append(v)
        elif (t != "irmod" or part in PART.get(r["key"], [])) and (t != "back" or v < 0.75):   # back: the chip that is missing
            ng.append(v)
    a.scatter(rng.uniform(-0.25, 0.25, len(ok)), ok, s=6, alpha=0.35, color="#2e9e4f", label=f"ชิ้นอยู่ครบ ({len(ok)})")
    a.scatter(1 + rng.uniform(-0.25, 0.25, len(ng)), ng, s=22, alpha=0.9, color="#d33", label=f"ชิ้นหาย ({len(ng)})")
    a.axhline(T[name], color="k", ls="--", lw=1.2)
    a.text(1.45, T[name], f"เกณฑ์ {T[name]:.2f}", va="bottom", ha="right", fontsize=9)
    a.set_xticks([0, 1]); a.set_xticklabels(["ครบ", "หาย"]); a.set_xlim(-0.6, 1.6)
    a.set_title(title, fontsize=11); a.grid(axis="y", alpha=0.25)
    a.legend(fontsize=8, loc="lower left")
ax[0].set_ylabel("คะแนนชิ้นส่วน (สูง = มีชิ้นส่วน)"); ax[4].set_ylabel("คะแนนชิ้นส่วน (สูง = มีชิ้นส่วน)")
fig.suptitle("ทุกจุด = บอร์ด 1 ภาพ · เส้นประ = เกณฑ์ที่ตั้งจากชุด train · " + " + ".join(p.replace(".csv", "") for p in sys.argv[2:]), fontsize=12)
fig.tight_layout()
fig.savefig(sys.argv[1])
print(sys.argv[1], len(rows))
