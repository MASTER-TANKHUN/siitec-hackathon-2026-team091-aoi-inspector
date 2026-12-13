"""rc1 evaluator: train (5 orient) + dev (5 orient) only. Hold pictures are removed BEFORE my_filter runs,
Bench run: hold_once.py.

python -X utf8 ev.py [script.py] [prompts.txt] [--err] [--tag NAME]
"""
import json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study")
import lab
from lab import so, h

HERE = Path(__file__).parent
ORIENTS = lab.ORIENTS
_cands = {}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); hh = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = w * hh
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I + 1e-9)


_sets = {}


def light_set(name):
    """(folder, records, classes) without loading the OWLv2 model or the embedding cache."""
    if name not in _sets:
        _sets[name] = so.load_set(name, str(lab.W))
    return _sets[name]


def cands_for(name, pt):
    """Candidates of one set for these prompts, cached on disk so workers never touch the GPU cache."""
    import hashlib, pickle
    key = (name, pt)
    if key not in _cands:
        f = HERE / "cand_cache" / f"{name}_{hashlib.md5(pt.encode()).hexdigest()[:10]}.pkl"
        if f.exists():
            _cands[key] = pickle.load(open(f, "rb"))
        else:
            b = lab.bench(name)
            _cands[key] = b.candidates(h.parse_prompts(pt, b.classes))
            f.parent.mkdir(exist_ok=True)
            pickle.dump(_cands[key], open(f, "wb"))
    return _cands[key]


def rows_for(pt, src, o, part=None):
    """(group, index, record, cands, found) for train + dev of one orientation. Hold never enters."""
    fn = so.load_code(src, "my_filter")
    out = []
    for sname, name in (("train", "train" if o == "r0" else f"trainrot_{o}"), ("bench", f"bench_{o}")):
        folder, records, _ = light_set(name)
        C = cands_for(name, pt)
        idx = [i for i in range(len(records)) if lab.part_of(sname, i) != "hold" and (part is None or records[i]["category"] == part)]
        recs = [records[i] for i in idx]; cs = [C[i] for i in idx]
        found = so.apply_filter(fn, folder, recs, cs)
        grp = "train" if sname == "train" else "dev"
        out += [(grp, i, r, c, f) for i, r, c, f in zip(idx, recs, cs, found)]
    return out


def evaluate(src, pt, err=False, part=None):
    classes = [c for c in light_set("train")[2] if part is None or c.startswith(part)]
    res = {"train": {}, "dev": {}}
    per = {"train": Counter(), "dev": Counter()}
    errs = defaultdict(list)
    for o in ORIENTS:
        rows = rows_for(pt, src, o, part)
        for g in ("train", "dev"):
            sel = [x for x in rows if x[0] == g]
            s, pc, marks = so.evaluate([x[2] for x in sel], [x[4] for x in sel], classes)
            res[g][o] = round(s, 4)
            for c, v in pc.items():
                per[g][c] += v["f1"] / len(ORIENTS)
            if err:
                for (grp, i, r, c, f), (fh, ah) in zip(sel, marks):
                    for a, hit in zip(r["boxes"], ah):
                        if hit: continue
                        same = sorted([d for d in c if d["label"] == a["label"]], key=lambda d: -d["score"])
                        hits = [(k + 1, round(d["score"], 4), round(iou(d["box"], a["box"]), 2))
                                for k, d in enumerate(same) if iou(d["box"], a["box"]) >= 0.5][:2]
                        errs[(g, a["label"])].append(("FN", o, r["file"], hits or "NO_CAND"))
                    truth = sorted({a["label"] for a in r["boxes"]}) or ["good"]
                    for d, hit in zip(f, fh):
                        if not hit:
                            errs[(g, d["label"])].append(("FP", o, r["file"], round(d["score"], 4), truth))
    out = {g: {"per_orient": res[g], "mean5": round(sum(res[g].values()) / 5, 4),
               "per_class": {c: round(v, 3) for c, v in per[g].items()}} for g in res}
    return out, errs


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--tag" in argv: k = argv.index("--tag"); argv = argv[:k] + argv[k + 2:]
    a = [x for x in argv if not x.startswith("--")]
    src = Path(a[0] if a else HERE / "script.py").read_text(encoding="utf-8")
    pt = Path(a[1] if len(a) > 1 else HERE / "prompts.txt").read_text(encoding="utf-8-sig")
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "run"
    t = time.time()
    out, errs = evaluate(src, pt, err="--err" in sys.argv)
    print(f"train0 {out['train']['per_orient']['r0']}  train5 {out['train']['mean5']}  "
          f"dev0 {out['dev']['per_orient']['r0']}  dev5 {out['dev']['mean5']}  ({time.time() - t:.0f}s)")
    print("dev per orient", out["dev"]["per_orient"])
    for c in out["dev"]["per_class"]:
        print(f"  {c:22s} train5 {out['train']['per_class'][c]:.3f}  dev5 {out['dev']['per_class'][c]:.3f}")
    if errs:
        for (g, c), L in sorted(errs.items()):
            fn = sum(1 for e in L if e[0] == "FN"); fp = len(L) - fn
            print(f"[{g}] {c}: FN {fn} FP {fp}")
        json.dump({f"{g}|{c}": L for (g, c), L in errs.items()}, open(HERE / f"errs_{tag}.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=0)
    json.dump(out, open(HERE / f"res_{tag}.json", "w", encoding="utf-8"), indent=1)
