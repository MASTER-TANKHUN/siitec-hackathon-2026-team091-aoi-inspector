"""Copy of neon/tools/stress_harsh.py for Claude: same loop, prints only (does not append to neon/results.jsonl), adds per-hazard counts."""
"""Same official app loop as tools/stress.py, but using tools/fx_harsh.py modes (real_spot, light_mono, harsh_suite, etc.).
Keeps tools/fx.py and tools/stress.py completely unchanged. Appends one line to neon/results.jsonl."""
import sys, time, json, collections
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
NEON = Path("D:/siit hack/final_kit_2/neon")  # copy of neon/tools/stress_harsh.py, read-only use of neon/
WORK = NEON.parent / "round2_work"
sys.path.insert(0, str(WORK)); sys.path.insert(0, str(NEON / "tools"))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
entry, split, N, mode = args[0], args[1], int(args[2]), args[3]
seed = int(args[4]) if len(args) > 4 else 7
if split not in ("practice", "train"):
    sys.exit("only practice / train here (VisA test = Claude's untouched final check)")
import numpy as np, torch
import fx_harsh, common, run_app
dev = "xpu" if getattr(torch, "xpu", None) and torch.xpu.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device=dev)
aug = fx_harsh.make(mode)
prompts, ns = run_app.load_entry(entry)
ns["print"] = lambda *a, **k: None
app = run_app.app
if split == "practice":
    items = [(k, common.TYPE[k], common.TRUTH[k], img) for k, img in common.practice()]
else:
    import visa
    items = list(visa.items("train"))
rng = np.random.default_rng(seed)
conf, per, colour = collections.Counter(), collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
bad, ms = [], []
t0 = time.time()
for key, typ, truth, img in items:
    for i in range(N):
        ns["history"] = []
        if "_last_good" in ns: ns["_last_good"] = None
        if "_bad_streak" in ns: ns["_bad_streak"] = 0
        if "_prev_thumb" in ns: ns["_prev_thumb"] = None
        v = img if aug.clean else aug.contest_view(img, rng, 1.0)
        seen, offset = v, None
        if "my_preprocess" in ns:
            out = ns["my_preprocess"](v.copy())
            if isinstance(out, tuple): seen, offset = out[0], (out[1], out[2])
            else: seen = out
            if seen.ndim == 2: seen = np.dstack([seen] * 3)
        dets = common.owl().find(seen, prompts, prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            if offset is not None: d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
            elif seen.shape[:2] != v.shape[:2]:
                sx, sy = v.shape[1] / seen.shape[1], v.shape[0] / seen.shape[0]
                d["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
        t1 = time.perf_counter()
        found = ns["my_filter"](v, [dict(d, box=list(d["box"])) for d in dets])
        ms.append((time.perf_counter() - t1) * 1000)
        cmds = ns["my_control"](found, {})
        got = run_app.verdict([cmds] if isinstance(cmds, str) else list(cmds or []))
        conf[(truth, got)] += 1
        per[(typ, truth)][0] += got == truth; per[(typ, truth)][1] += 1
        c = aug.last_colour[0]
        if c: colour[c][0] += got == truth; colour[c][1] += 1
        if got != truth:
            bad.append((key, i, c, truth, got, found[0].get("why", "") if found else "no board"))
tot = sum(conf.values()); ok = sum(n for (a, b), n in conf.items() if a == b)
ng_tot = sum(n for (a, b), n in conf.items() if a != "ok"); ng_ok = sum(n for (a, b), n in conf.items() if a != "ok" and a == b)
ng_pass = sum(n for (a, b), n in conf.items() if a != "ok" and b == "ok")
ok_tot = tot - ng_tot; ok_ok = conf[("ok", "ok")]
print(f"{entry} {split} N={N} mode={mode} seed={seed} dev={dev}: {ok}/{tot} = {ok / tot:.3f} | OK {ok_ok}/{ok_tot} | "
      f"NG {ng_ok}/{ng_tot} | NG->OK {ng_pass} | my_filter {np.median(ms):.0f} ms median, {max(ms):.0f} max | {time.time() - t0:.0f} s")
if colour: print("  per colour:", {c: f"{a}/{b}" for c, (a, b) in colour.items()})
for (a, b), n in sorted(conf.items()):
    if a != b: print(f"  wrong: {a} -> {b} x{n}")
for b in bad[:20]: print("  bad", b)
haz = collections.Counter(); hazn = collections.Counter()
for key, typ, truth, img in items: pass
print("  per hazard (i % 7):", end=" ")
wrong_i = collections.Counter(b[1] for b in bad)
print({i: f"{len(items) - wrong_i[i]}/{len(items)}" for i in range(N)})
