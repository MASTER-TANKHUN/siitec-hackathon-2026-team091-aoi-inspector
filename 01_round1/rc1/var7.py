"""Round 7: size prior between broken_large and broken_small (train+dev answers: large >= 0.108, small <= 0.239).
A kept box whose size falls clearly in the other class's range takes the other label, but only if OWLv2 gave
that label for the exact same box (OWLv2 boxes are shared across prompts), so the output is still an OWLv2 detection."""
OLD = '''    selected = _rank_owl_candidates(image, detections)
    out = []'''
def new(lo, hi):
    return f'''    selected = _rank_owl_candidates(image, detections)
    _ha, _wa = image.shape[:2]
    _swap = {{"bottle_broken_small": "bottle_broken_large", "bottle_broken_large": "bottle_broken_small"}}
    for _k, _d in enumerate(selected):
        if _d["label"] not in _swap:
            continue
        _b = _d["box"]
        _sz = ((_b[2] - _b[0]) * (_b[3] - _b[1])) / max(_wa * _ha, 1)
        if (_d["label"] == "bottle_broken_small" and _sz >= {hi}) or (_d["label"] == "bottle_broken_large" and _sz < {lo}):
            _alt = [o for o in detections if o["label"] == _swap[_d["label"]] and list(o["box"]) == list(_b)]
            if _alt and not any(s["label"] == _swap[_d["label"]] and list(s["box"]) == list(_b) for s in selected):
                selected[_k] = dict(_d, label=_swap[_d["label"]])
    out = []'''
VARIANTS = [("size_swap_10_25", [(OLD, new(0.10, 0.25))])]
