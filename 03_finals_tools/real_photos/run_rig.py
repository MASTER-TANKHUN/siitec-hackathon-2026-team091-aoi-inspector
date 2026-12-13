"""Snapshot-run entries on rig webcam photos labelled in labels.json. from round2_work/: python run_rig.py <rig_dir> <entries...>"""
import sys, json, os, cv2
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"): sys.modules[m] = mock.MagicMock()
sys.path.insert(0, ".")
import common, run_app
_o = common.sio.Owl; common.sio.load_owl = lambda device=None: _o(device="cpu")
D, entries = sys.argv[1], sys.argv[2:]
lab = json.load(open(os.path.join(D, "labels.json"), encoding="utf-8"))["labels"]
loaded = [(e, *run_app.load_entry(e)) for e in entries]
for _, _, ns in loaded: ns["print"] = lambda *a, **k: None
score = {e: [0, 0, 0, 0] for e in entries}   # right, n, red-LED right, NG->OK
for shot, card in sorted(lab.items()):
    exp = common.TRUTH[card[:2]]
    im = cv2.cvtColor(cv2.imread(os.path.join(D, shot + ".jpg")), cv2.COLOR_BGR2RGB)
    row = []
    for e, prompts, ns in loaded:
        ns["history"] = []; ns["_last_good"] = None
        found, cmds = run_app.run_one(prompts, ns, im)
        got = run_app.verdict(cmds); fd = found[0] if found else {}
        sc = score[e]; sc[0] += got == exp; sc[1] += 1; sc[2] += (got == "ok") == (exp == "ok"); sc[3] += exp != "ok" and got == "ok"
        row.append(f"{got:6s}{'X' if got != exp else ' '} m{fd.get('match', 0):.2f}")
    print(f"{shot:9s} {card} exp {exp:6s} | " + " | ".join(row), flush=True)
for e in entries:
    a, n, red, bad = score[e]
    print(f"{e}: {a}/{n} right · red LED right {red}/{n} · points {2*red + 2*a}/{4*n} · NG->OK {bad}")
