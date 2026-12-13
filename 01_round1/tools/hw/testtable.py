"""Test table from pipeline CSV logs: what was decided, how often it was wrong (by cost), how long, did the board obey.

  python -X utf8 -m hw.testtable logs/*.csv [--out report.md] [--png chart.png]
"""
import argparse, csv, glob
from collections import defaultdict
from pathlib import Path


def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def _pct(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def metrics(rows):
    lab = [r for r in rows if r.get("truth") in ("PASS", "REJECT")]
    dec = lambda r: r["decision"]
    m = {"n": len(rows), "n_labeled": len(lab)}
    m["correct"] = sum(dec(r) == r["truth"] for r in lab)
    m["review"] = sum(dec(r) == "REVIEW" for r in lab)
    m["escape"] = sum(r["truth"] == "REJECT" and dec(r) == "PASS" for r in lab)        # defect let through: costly
    m["false_reject"] = sum(r["truth"] == "PASS" and dec(r) == "REJECT" for r in lab)   # good part thrown away
    n = max(1, len(lab))
    m["accuracy"] = m["correct"] / n
    m["review_rate"] = m["review"] / n
    m["accuracy_decided"] = m["correct"] / max(1, len(lab) - m["review"])
    dev = [r for r in rows if r.get("device_ok") in ("0", "1")]
    m["device_ok_rate"] = (sum(r["device_ok"] == "1" for r in dev) / len(dev)) if dev else float("nan")
    for k in ("t_model_ms", "t_device_ms", "t_total_ms"):
        v = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
        m[k + "_p50"], m[k + "_p95"] = _pct(v, 0.5), _pct(v, 0.95)
    return m


def by_condition(rows):
    g = defaultdict(list)
    for r in rows:
        g[r.get("condition") or "-"].append(r)
    return {k: metrics(v) for k, v in sorted(g.items())}


def confusion(rows):
    t = defaultdict(int)
    for r in rows:
        if r.get("truth") in ("PASS", "REJECT"):
            t[(r["truth"], r["decision"])] += 1
    return t


def report(rows):
    out = ["| condition | n | correct | REVIEW | defect let through | good part rejected | board OK | model p50 ms | total p95 ms |",
           "|---|---|---|---|---|---|---|---|---|"]
    allm = metrics(rows)
    for k, m in list(by_condition(rows).items()) + [("**all**", allm)]:
        out.append(f"| {k} | {m['n']} | {m['correct']}/{m['n_labeled']} ({m['accuracy']:.0%}) | {m['review_rate']:.0%} | {m['escape']} | "
                   f"{m['false_reject']} | {m['device_ok_rate']:.0%} | {m['t_model_ms_p50']:.0f} | {m['t_total_ms_p95']:.0f} |")
    c = confusion(rows)
    out += ["", "| truth \\ decision | PASS | REJECT | REVIEW |", "|---|---|---|---|"]
    for t in ("PASS", "REJECT"):
        out.append(f"| {t} | {c[(t, 'PASS')]} | {c[(t, 'REJECT')]} | {c[(t, 'REVIEW')]} |")
    return "\n".join(out)


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bc = by_condition(rows)
    ks = list(bc)
    fig, ax = plt.subplots(figsize=(max(5, len(ks) * 1.2), 3.5))
    bottom = [0.0] * len(ks)
    for name, key, col in (("correct", "correct", "#2e9d5b"), ("REVIEW", "review", "#e0a100"),
                           ("defect let through", "escape", "#d23b3b"), ("good rejected", "false_reject", "#7a5195")):
        vals = [bc[k][key] / max(1, bc[k]["n_labeled"]) for k in ks]
        ax.bar(ks, vals, bottom=bottom, label=name, color=col)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylim(0, 1); ax.set_ylabel("share of labeled parts"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+"); ap.add_argument("--out"); ap.add_argument("--png")
    a = ap.parse_args()
    paths = [p for g in a.logs for p in glob.glob(g)]
    rows = load(paths)
    md = report(rows)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n", encoding="utf-8")
    if a.png:
        chart(rows, a.png)


if __name__ == "__main__":
    main()
