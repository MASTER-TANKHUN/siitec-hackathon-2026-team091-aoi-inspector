"""Rig photos x simulated attack bulb (real_photos/light_sim.py), snapshot. from round2_work/:
python run_rig_light.py <rig_dir> <fail_dir> <device> <entries...>
Each photo gets all 7 colours; strength by colour (light_sim.K_RANGE), geometry bulb 70 % / spot 30 %, AWB lag, split frames, haze, ball in frame; fixed seeds."""
import sys, json, os, cv2, numpy as np, collections
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"): sys.modules[m] = mock.MagicMock()
sys.path.insert(0, ".")
sys.path.insert(0, "../real_photos")
import common, run_app
from light_sim import attack, COLOURS
D, FAIL, dev, entries = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
_o = common.sio.Owl; common.sio.load_owl = lambda device=None: _o(device=dev)
os.makedirs(FAIL, exist_ok=True)
lab = json.load(open(os.path.join(D, "labels.json"), encoding="utf-8"))["labels"]
loaded = [(e, *run_app.load_entry(e)) for e in entries]
for _, _, ns in loaded: ns["print"] = lambda *a, **k: None
tot = {e: collections.Counter() for e in entries}
for pi, (shot, card) in enumerate(sorted(lab.items())):
    exp = common.TRUTH[card[:2]]
    base = cv2.cvtColor(cv2.imread(os.path.join(D, shot + ".jpg")), cv2.COLOR_BGR2RGB)
    for ci, col in enumerate(COLOURS):
        rng = np.random.default_rng(1000 + 7 * pi + ci)
        im, info = attack(base, col, rng)
        k, geom = info["k"], info["geom"]
        kb = "k<0.7" if k < 0.7 else "k>=0.7"
        row = []
        for e, prompts, ns in loaded:
            ns["history"] = []; ns["_last_good"] = None
            found, cmds = run_app.run_one(prompts, ns, im)
            got = run_app.verdict(cmds)
            right, red = got == exp, (got == "ok") == (exp == "ok")
            c = tot[e]
            for key in ("all", col, geom, kb):
                c[key + ":n"] += 1; c[key + ":right"] += right
            c["pts"] += 2 * red + 2 * right; c["ng_ok"] += exp != "ok" and got == "ok"
            if not right:
                cv2.imwrite(f"{FAIL}/{os.path.basename(e)[:12]}_{shot}_{col}_{geom}_k{k:.2f}_{got}.jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            row.append(f"{got:6s}{'X' if not right else ' '}")
        print(f"{shot:9s} {card} {exp:6s} {col:7s} {geom:8s} k={k:.2f} {'SPLIT' if 'split' in info else ''}{'BALL' if info.get('ball') else ''} | " + " | ".join(row), flush=True)
print()
for e in entries:
    c = tot[e]; n = c["all:n"]
    print(f"== {e}: {c['all:right']}/{n} right · points {c['pts']}/{4*n} · NG->OK {c['ng_ok']}")
    print("   " + " · ".join(f"{k} {c[k+':right']}/{c[k+':n']}" for k in COLOURS + ["bulb", "spot", "k<0.7", "k>=0.7"]))
