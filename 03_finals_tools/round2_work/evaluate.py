"""Full app loop (my_preprocess -> OWLv2 -> my_filter -> my_control) on a picture set -> light accuracy.
usage: python evaluate.py entry practice|train|test N strength [seed]
strength 0 = the pictures as they are; > 0 = printed card under a webcam (aug.contest_view), N views each."""
import sys, collections
from common import *
from aug import contest_view
from run_app import load_entry, run_one, verdict

entry, src, N, s = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
prompts, ns = load_entry(entry)
ns["print"] = lambda *a, **k: None
if src == "practice":
    items = [(k, TYPE[k], TRUTH[k], img) for k, img in practice()]
else:
    import visa
    items = visa.items(src)
rng = np.random.default_rng(seed)
conf, per = collections.Counter(), collections.defaultdict(lambda: [0, 0])
bad = []
for key, typ, truth, img in items:
    for i in range(N):
        ns["history"] = []
        v = contest_view(img, rng, s) if s > 0 else img
        found, cmds = run_one(prompts, ns, v)
        got = verdict(cmds)
        conf[(truth, got)] += 1
        per[(typ, truth)][0] += got == truth
        per[(typ, truth)][1] += 1
        if got != truth:
            bad.append((key, i, truth, got, found[0].get("why", "") if found else "no board"))
tot = sum(conf.values())
ok = sum(n for (a, b), n in conf.items() if a == b)
ngs = [(a, b, n) for (a, b), n in conf.items() if a != "ok"]
ng_ok = sum(n for a, b, n in ngs if a == b)
ng_tot = sum(n for a, b, n in ngs)
print(f"{entry} {src} N={N} s={s}: {ok}/{tot} = {ok / tot:.3f} | OK boards {per_ok if (per_ok := sum(v[0] for k, v in per.items() if k[1] == 'ok')) else 0}/"
      f"{sum(v[1] for k, v in per.items() if k[1] == 'ok')} | NG boards {ng_ok}/{ng_tot}")
for k in sorted(per):
    print(f"  {k[0]:6s} {k[1]:6s} {per[k][0]}/{per[k][1]}")
for (a, b), n in sorted(conf.items()):
    if a != b:
        print(f"  wrong: {a} -> {b} x{n}")
for b in bad[:25]:
    print("  bad", b)
import json
with open("results.jsonl", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"entry": entry, "src": src, "N": N, "strength": s, "seed": seed, "acc": ok / tot, "n": tot,
                         "ok_correct": sum(v[0] for k, v in per.items() if k[1] == "ok"),
                         "ok_n": sum(v[1] for k, v in per.items() if k[1] == "ok"), "ng_correct": ng_ok, "ng_n": ng_tot,
                         "per": {f"{a}/{b}": v for (a, b), v in per.items()},
                         "conf": {f"{a}>{b}": n for (a, b), n in conf.items()}}, ensure_ascii=False) + "\n")
