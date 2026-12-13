"""Generic my_filter for any classes + a fast tuner that fits its numbers on the tune pictures.
The written script imports math only (allowed: math/numpy/cv2) and returns original OWLv2 detections."""
import json, math
from collections import Counter

TEMPLATE = '''import math

# Generic filter (made by onsite/baseline.py): per-class score threshold, size window, overlap merging.
THRESHOLD = {threshold}
SIZE = {size}
MAX_PER_CLASS = {max_per_class}
OVERLAP = {overlap}
CROSS_CLASS_NMS = {cross}
ONE_CLASS = {one_class}
SOFT = {soft}
MAX_BOXES = 10


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def my_filter(image, detections):
    h_img, w_img = image.shape[:2]
    keep, count = [], {{}}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c not in THRESHOLD or d["score"] < THRESHOLD[c]:
            continue
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / float(w_img * h_img)
        lo, hi = SIZE.get(c, (0.0, 1.0))
        if size < lo or size > hi:
            continue
        if any(iou(d["box"], k["box"]) > OVERLAP for k in keep if CROSS_CLASS_NMS or k["label"] == c):
            continue
        if count.get(c, 0) >= MAX_PER_CLASS.get(c, 10):
            continue
        count[c] = count.get(c, 0) + 1
        keep.append(d)
    if ONE_CLASS and keep:
        top = keep[0]
        keep = [k for k in keep if k["label"] == top["label"] or k["score"] >= SOFT * top["score"]]
    return keep[:MAX_BOXES]


def my_draw(image, found, answers):
    return image
'''


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def simulate(p, recs, cands):
    """Same logic as TEMPLATE's my_filter, without reading pictures (fast tuning)."""
    out = []
    for r, ds in zip(recs, cands):
        W, H = r["width"], r["height"]
        keep, count = [], Counter()
        for d in sorted(ds, key=lambda d: -d["score"]):
            c = d["label"]
            if c not in p["threshold"] or d["score"] < p["threshold"][c]:
                continue
            b = d["box"]; size = (b[2] - b[0]) * (b[3] - b[1]) / float(W * H)
            lo, hi = p["size"].get(c, (0.0, 1.0))
            if size < lo or size > hi:
                continue
            if any(_iou(b, k["box"]) > p["overlap"] for k in keep if p["cross"] or k["label"] == c):
                continue
            if count[c] >= p["max_per_class"].get(c, 10):
                continue
            count[c] += 1
            keep.append(d)
        if p["one_class"] and keep:
            top = keep[0]
            keep = [k for k in keep if k["label"] == top["label"] or k["score"] >= p["soft"] * top["score"]]
        out.append(keep[:10])
    return out


def write_script(p):
    def block(d, fmt):
        return "{\n" + "".join(f'    "{c}": {fmt(v)},\n' for c, v in d.items()) + "}"
    return TEMPLATE.format(threshold=block(p["threshold"], lambda v: round(v, 4)),
                           size=block(p["size"], lambda v: f"({round(v[0], 5)}, {round(v[1], 5)})"),
                           max_per_class=block(p["max_per_class"], int), overlap=p["overlap"], cross=p["cross"],
                           one_class=p["one_class"], soft=p["soft"])


def size_windows(ws, group="tune", margin=2.0):
    """Per-class size window from the answer boxes: [min/margin, max*margin]."""
    _, recs, _ = ws.set("r0")
    sz = {c: [] for c in ws.classes}
    for i in ws.indices(group):
        r = recs[i]
        for a in r["boxes"]:
            b = a["box"]; sz[a["label"]].append((b[2] - b[0]) * (b[3] - b[1]) / float(r["width"] * r["height"]))
    out = {}
    for c, v in sz.items():
        out[c] = (min(v) / margin, min(1.0, max(v) * margin)) if v else (0.0, 1.0)
    return out


def max_boxes(ws, group="tune"):
    _, recs, _ = ws.set("r0")
    m = Counter()
    for i in ws.indices(group):
        cnt = Counter(a["label"] for a in recs[i]["boxes"])
        for c, n in cnt.items():
            m[c] = max(m[c], n)
    return {c: max(1, m[c]) for c in ws.classes}


def tune(ws, prompts_text, group="tune", orients=("r0", "r90", "r180", "r270", "mirror"), rounds=3, log=print):
    """Coordinate ascent on per-class thresholds (+ the 4 switches), objective = mean over orientations of
    mean-class F1 on the tune pictures. Thresholds are picked at the middle of the best plateau."""
    so = ws.so
    data = []
    for o in orients:
        _, recs, _ = ws.set(o)
        C = ws.candidates(o, prompts_text)
        idx = ws.indices(group)
        data.append(([recs[i] for i in idx], [C[i] for i in idx]))

    def score(p):
        return sum(so.evaluate(r, simulate(p, r, c), ws.classes)[0] for r, c in data) / len(data)

    p = {"threshold": {c: 0.1 for c in ws.classes}, "size": size_windows(ws, group), "max_per_class": max_boxes(ws, group),
         "overlap": 0.5, "cross": True, "one_class": False, "soft": 0.8}
    best = score(p)
    for rnd in range(rounds):
        for c in ws.classes:
            vals = sorted({round(d["score"], 4) for r, cs in data for ds in cs for d in ds if d["label"] == c})
            if not vals:
                continue
            grid = sorted(set([vals[min(len(vals) - 1, int(q * (len(vals) - 1)))] for q in [k / 40 for k in range(41)]]))
            res = []
            for v in grid:
                q = dict(p, threshold=dict(p["threshold"], **{c: v}))
                res.append((v, score(q)))
            top = max(s for _, s in res)
            plateau = [v for v, s in res if s >= top - 1e-6]
            v = plateau[len(plateau) // 2]
            p["threshold"][c] = v
            best = top
        for key, opts in (("cross", [True, False]), ("one_class", [False, True]), ("overlap", [0.3, 0.4, 0.5, 0.6]),
                          ("soft", [0.6, 0.7, 0.8, 0.9])):
            res = [(o, score(dict(p, **{key: o}))) for o in opts]
            o, s = max(res, key=lambda x: x[1])
            if s > best + 1e-6:
                p[key], best = o, s
        log(f"  tune round {rnd + 1}: {best:.4f}")
    return p, best
