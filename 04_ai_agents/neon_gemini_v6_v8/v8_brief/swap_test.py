"""Card-swap carry-over test on real rig photos, through the official loop order with a fake clock.
usage (any folder):  python -X utf8 swap_test.py <cache.npz-dir> <gap_s> <entry...>
For every ordered pair (A, B) of same-board-type cards with different card ids: reset state, feed A x3, then B x3
(gap_s seconds between snapshots, B placed at A's spot = the rig photo of B). Reports B's 1st/2nd/3rd answers.
OWLv2 detections per photo are computed once (CPU) with the entry's my_preprocess and cached."""
import sys, os, json, time, pickle
import time as _time
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"): sys.modules[m] = mock.MagicMock()
from pathlib import Path as _P
_K = _P(__file__).resolve().parents[2]
sys.path.insert(0, str(_K / "round2_work"))
import numpy as np, cv2
import common, run_app
_o = common.sio.Owl; common.sio.load_owl = lambda device=None: _o(device="cpu")
app = run_app.app

RIG = str(_K / "real_photos" / "rig_20261212_1435_normal")
cache_dir, gap = sys.argv[1], float(sys.argv[2])
entries = sys.argv[3:]
lab = json.load(open(os.path.join(RIG, "labels.json"), encoding="utf-8"))["labels"]
shots = {}                                    # card id -> shot (first shot of each card; drop the 05 duplicate)
for shot, card in sorted(lab.items()):
    shots.setdefault(card, shot)
os.makedirs(cache_dir, exist_ok=True)


def dets_for(entry, prompts, ns, shot):
    key = os.path.join(cache_dir, f"{os.path.basename(os.path.normpath(entry))}_{shot}.pkl")
    img = cv2.cvtColor(cv2.imread(os.path.join(RIG, shot + ".jpg")), cv2.COLOR_BGR2RGB)
    if os.path.exists(key):
        return img, pickle.load(open(key, "rb"))
    seen, offset = img, None
    if "my_preprocess" in ns:
        out = ns["my_preprocess"](img.copy())
        if isinstance(out, tuple): seen, offset = out[0], (out[1], out[2])
        else: seen = out
    dets = common.owl().find(seen, prompts, prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        if offset is not None: d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
    pickle.dump(dets, open(key, "wb"))
    return img, dets


for entry in entries:
    prompts, ns = run_app.load_entry(entry)
    ns["print"] = lambda *a, **k: None
    clock = [1000.0]
    class T:
        time = staticmethod(lambda: clock[0])
        perf_counter = staticmethod(_time.perf_counter)
    ns["time"] = T
    fresh = {k: ns[k] for k in ("history", "_last_good", "_bad_streak", "_prev_thumb", "_last_res") if k in ns}
    data = {c: dets_for(entry, prompts, ns, s) for c, s in shots.items()}
    n = wrong1 = wrong_any = ngok = okng = 0
    fails = []
    cards = sorted(shots)
    for a in cards:
        for b in cards:
            if a == b or common.TYPE[a[:2]] != common.TYPE[b[:2]]:
                continue
            for k, v in fresh.items():
                ns[k] = [] if isinstance(v, list) else v
            seq = []
            for c in (a, a, a, b, b, b):
                img, dets = data[c]
                clock[0] += gap
                found = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in dets])
                cmds = ns["my_control"](found, {})
                seq.append(run_app.verdict([cmds] if isinstance(cmds, str) else list(cmds or [])))
            exp = common.TRUTH[b[:2]]
            got = seq[3:]
            n += 1
            wrong1 += got[0] != exp
            wrong_any += any(g != exp for g in got)
            ngok += exp != "ok" and "ok" in got
            okng += exp == "ok" and any(g != "ok" for g in got)
            if any(g != exp for g in got):
                fails.append(f"{a}->{b} exp {exp}: {' '.join(got)}")
    print(f"== {entry} gap {gap}s: pairs {n} · 1st answer wrong {wrong1} · any of 3 wrong {wrong_any} · NG->OK pairs {ngok} · OK->NG pairs {okng}")
    for f in fails:
        print("   ", f)
