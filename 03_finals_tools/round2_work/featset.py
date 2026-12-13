"""Feature rows of an entry's measure() on (augmented) pictures -> CSV, then per-feature separation report.
usage: python featset.py entry practice N strength out.csv"""
import sys, csv
from common import *
from aug import contest_view
from run_app import load_entry


def rows(ns, items, N, strength, seed=1):
    o = owl()
    rng = np.random.default_rng(seed)
    for key, typ, truth, img in items:
        for i in range(N):
            v = contest_view(img, rng, strength) if strength > 0 else img
            dets = o.find(v, prompts, prompts.negatives, threshold=0.05)[:50]
            boards = [d for d in dets if d["score"] >= ns["BOARD_MIN"]]
            best = max(boards, key=lambda d: d["score"]) if boards else None
            f = ns["measure"](v, best["box"] if best else None)
            r = {"key": key, "aug": i, "type": typ, "truth": truth, "found": f is not None}
            if f:
                for a, b in f.items():
                    if isinstance(b, (int, float)): r[a] = round(float(b), 4)
                    elif isinstance(b, list) and b and isinstance(b[0], float):
                        for j, x in enumerate(b): r[f"{a}{j}"] = round(x, 4)
                        r[f"{a}_min"] = round(min(b), 4)
                kind, res, why = ns["decide"](f)
                r["pred_type"], r["pred"] = kind, res
            yield r


if __name__ == "__main__":
    entry, src, N, s, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    prompts, ns = load_entry(entry)
    if src == "practice":
        items = [(k, TYPE[k], TRUTH[k], img) for k, img in practice()]
    else:
        import visa
        items = visa.items(src)
    R = list(rows(ns, items, N, s))
    keys = sorted({k for r in R for k in r}, key=lambda k: (k not in ("key", "aug", "type", "truth", "pred_type", "pred"), k))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(R)
    n = len(R)
    print(f"{out}: {n} rows, type acc {sum(r.get('pred_type') == r['type'] for r in R) / n:.3f}, "
          f"result acc {sum(r.get('pred') == r['truth'] for r in R) / n:.3f}")
