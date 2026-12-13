"""Fast CPU benchmark of the ACTUAL self-contained candidates/v6_neon/script.py
across ALL 7 cached splits + 22 real photos + 3-round continuous video + exact per-mode latency."""
import sys, json, time, collections
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()

NEON = Path(__file__).resolve().parents[1]
WORK = NEON.parent / "round2_work"
sys.path.insert(0, str(WORK))
import numpy as np, cv2, run_app

cand = sys.argv[1] if len(sys.argv) > 1 else "candidates/v6_neon"
_, ns = run_app.load_entry(str(NEON / cand))
ns["print"] = lambda *a, **k: None

idx = json.loads((NEON / "scratch" / "owl_cache" / "index.json").read_text(encoding="utf-8"))
img_dir = NEON / "scratch" / "owl_cache" / "imgs"
splits_rec, real_rec, cont_rec = idx["splits"], idx.get("real", []), idx.get("continuous", [])

imgs = {}
for r in splits_rec + real_rec + cont_rec:
    if r["img"] not in imgs:
        imgs[r["img"]] = cv2.cvtColor(cv2.imread(str(img_dir / r["img"])), cv2.COLOR_BGR2RGB)

SPLIT_ORDER = ["clean", "contest", "white_glare_shadow", "light_strong", "real_spot", "white_light_mono", "harsh_suite"]
by_split = {s: [r for r in splits_rec if r["split"] == s] for s in SPLIT_ORDER}

print(f"=== Evaluating {cand} on 834 cached frames ===", flush=True)
tot_ng_ok = 0
for sname in SPLIT_ORDER:
    recs = by_split[sname]
    ok = 0; ng = 0; ts = []; errs = []
    for r in recs:
        ns["history"] = []
        if "_last_good" in ns: ns["_last_good"] = None
        if "_bad_streak" in ns: ns["_bad_streak"] = 0
        if "_prev_thumb" in ns: ns["_prev_thumb"] = None
        im = imgs[r["img"]]
        dets = [dict(d, box=list(d["box"])) for d in r["dets_sp"]]
        t0 = time.perf_counter()
        ns["my_preprocess"](im)
        found = ns["my_filter"](im, dets)
        ts.append((time.perf_counter() - t0) * 1000)
        cmds = ns["my_control"](found, {})
        got = run_app.verdict(list(cmds or []))
        if got == r["truth"]:
            ok += 1
        else:
            if r["truth"] != "ok" and got == "ok": ng += 1
            errs.append((r["key"], r["i"], r["colour"], r["truth"], got, found[0].get("why", "") if found else "no board"))
    tot_ng_ok += ng
    conf = collections.Counter(f"{e[3]}->{e[4]}" for e in errs)
    print(f"  [{sname:20s}] {ok:3d}/{len(recs):3d} = {100*ok/len(recs):5.1f}% | NG->OK={ng} | med={np.median(ts):5.1f}ms p90={np.percentile(ts,90):5.1f}ms max={max(ts):5.1f}ms | {dict(conf)}", flush=True)
    if sname in ("real_spot", "light_strong") or ng > 0:
        for e in errs[:8]:
            print("    ", e)

# Real 22 uncropped
rok = 0; rng = 0; rts = []; rerrs = []
for r in real_rec:
    ns["history"] = []
    if "_last_good" in ns: ns["_last_good"] = None
    if "_bad_streak" in ns: ns["_bad_streak"] = 0
    if "_prev_thumb" in ns: ns["_prev_thumb"] = None
    im = imgs[r["img"]]
    dets = [dict(d, box=list(d["box"])) for d in r["dets_sp"]]
    t0 = time.perf_counter()
    ns["my_preprocess"](im)
    found = ns["my_filter"](im, dets)
    rts.append((time.perf_counter() - t0) * 1000)
    got = run_app.verdict(list(ns["my_control"](found, {}) or []))
    if got == r["truth"]: rok += 1
    else:
        if r["truth"] != "ok" and got == "ok": rng += 1
        rerrs.append((r["key"], r["truth"], got, found[0].get("why", "") if found else "no board"))
tot_ng_ok += rng
print(f"  [{'real_22_uncropped':20s}] {rok:3d}/{len(real_rec):3d} = {100*rok/len(real_rec):5.1f}% | NG->OK={rng} | med={np.median(rts):5.1f}ms", flush=True)
for e in rerrs:
    print("    ", e)
print(f"TOTAL SNAPSHOT NG->OK = {tot_ng_ok}", flush=True)

# Continuous 3-round cycling-bulb
sim_clock = [1000.0]
class FakeTime:
    @staticmethod
    def time(): return sim_clock[0]
ns["time"] = FakeTime
stats = {}; prev_round = None; cur_preds = []; last_card = None
def _flush(rn, tr, preds):
    if not preds: return
    st = stats[rn]; st["cards"] += 1
    tail = preds[-3:]
    if all(p == tr for p in tail): st["clean"] += 1
    if max(set(tail), key=tail.count) == tr: st["maj"] += 1
    sw = next((i for i, p in enumerate(preds) if p == tr), len(preds))
    st["sw"] += sw
    if sw < len(preds):
        for a, b in zip(preds[sw:], preds[sw + 1:]):
            if a != b: st["flk"] += 1
for r in cont_rec:
    rn = r["round"]
    if rn != prev_round:
        if last_card: _flush(*last_card, cur_preds); cur_preds = []; last_card = None
        stats[rn] = {"cards": 0, "clean": 0, "maj": 0, "fr": 0, "fr_ok": 0, "ng_ok": 0, "flk": 0, "sw": 0, "bfp": 0, "btot": 0}
        ns["history"] = []; ns["_last_good"] = None; ns["_bad_streak"] = 0; ns["_prev_thumb"] = None
        prev_round = rn
    sim_clock[0] = r["t"]
    ns["my_preprocess"](imgs[r["img"]])
    found = ns["my_filter"](imgs[r["img"]], [dict(d, box=list(d["box"])) for d in r["dets_sp"]])
    got = run_app.verdict(list(ns["my_control"](found, {}) or []))
    if r["truth"] == "none":
        if last_card: _flush(*last_card, cur_preds); cur_preds = []; last_card = None
        stats[rn]["btot"] += 1
        if got != "none": stats[rn]["bfp"] += 1
    else:
        if r["frame_in_card"] == 0:
            if last_card: _flush(*last_card, cur_preds)
            cur_preds = []; last_card = (rn, r["truth"])
        cur_preds.append(got); stats[rn]["fr"] += 1
        if got == r["truth"]: stats[rn]["fr_ok"] += 1
        if r["truth"] != "ok" and got == "ok": stats[rn]["ng_ok"] += 1
if last_card: _flush(*last_card, cur_preds)
print("\n=== Continuous 3-Round Cycling-Bulb (dt=1.05s/f) ===", flush=True)
for rn, s in stats.items():
    print(f"  {rn:22s}: settled {s['clean']:2d}/{s['cards']} (maj {s['maj']:2d}/{s['cards']}) | "
          f"frames {s['fr_ok']:2d}/{s['fr']} ({100*s['fr_ok']/max(1,s['fr']):5.1f}%) | "
          f"flickers {s['flk']:2d} | sw {s['sw']/max(1,s['cards']):.2f}f | NG->OK {s['ng_ok']} | blk_fp {s['bfp']}/{s['btot']}", flush=True)
