"""Rig-like framing: find the main card with OWLv2 'a circuit board' on the full photo, crop 4:3 so the board is ~1/3 of the
frame width, resize 640x480, then snapshot-run the entries.  from round2_work/: python -X utf8 run_slop_crop.py <dir> <out> <entries...>"""
import sys, glob, os, cv2, numpy as np
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"): sys.modules[m] = mock.MagicMock()
sys.path.insert(0, ".")
import torch, common, run_app
_o = common.sio.Owl; common.sio.load_owl = lambda device=None: _o(device="xpu" if torch.xpu.is_available() else "cpu")
D, S, entries = sys.argv[1], sys.argv[2], sys.argv[3:]
EXPECT = {"43293_0": "ok"}
lit = {f"{n}_0" for n in range(43296, 43305)}
loaded = [(e, *run_app.load_entry(e)) for e in entries]
for _, _, ns in loaded: ns["print"] = lambda *a, **k: None
score = {e: [0, 0, 0, 0, 0] for e in entries}                 # right, n, right lit, n lit, NG->OK
tiles = []
for f in sorted(glob.glob(D + "/*.jpg")):
    key = os.path.basename(f)[:-4]; exp = EXPECT.get(key, "ic")
    full = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    small = cv2.resize(full, (full.shape[1] // 2, full.shape[0] // 2))
    dets = common.owl().detect(small, ["a circuit board"], threshold=0.05)
    if not dets: print(key, "no board found on full photo"); continue
    x1, y1, x2, y2 = [2 * v for v in max(dets, key=lambda d: d["score"])["box"]]
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    w = 3.0 * side; h = w * 0.75
    x0, y0 = int(np.clip(cx - w / 2, 0, full.shape[1] - w)), int(np.clip(cy - h / 2, 0, full.shape[0] - h))
    crop = full[max(y0, 0):int(y0 + h), max(x0, 0):int(x0 + w)]
    im = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_AREA)
    row = []
    for e, prompts, ns in loaded:
        ns["history"] = []; ns["_last_good"] = None
        found, cmds = run_app.run_one(prompts, ns, im)
        got = run_app.verdict(cmds); fd = found[0] if found else {}
        sc = score[e]; sc[0] += got == exp; sc[1] += 1; sc[4] += exp != "ok" and got == "ok"
        if key in lit: sc[2] += got == exp; sc[3] += 1
        fixed = "fix" if "light_fix" in ns and ns["light_fix"](im) is not im else "   "
        row.append(f"{got:5s}{' X' if got != exp else '  '} m{fd.get('match', 0):.2f} {fixed}")
        if e == entries[-1]:
            d = ns["my_draw"](im, found, {}).copy(); cv2.putText(d, f"{key} exp={exp}", (8, 470), 0, 0.6, (255, 0, 0), 2)
            tiles.append(cv2.resize(d, (320, 240)))
    print(f"{key:14s} {'LIGHT' if key in lit else '     '} exp {exp:3s} | " + " | ".join(row))
for e in entries:
    a, n, al, nl, bad = score[e]; print(f"{e}: {a}/{n} all · {al}/{nl} coloured light · NG->OK {bad}")
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(S + "/crop_grid.jpg", cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]), cv2.COLOR_RGB2BGR))
