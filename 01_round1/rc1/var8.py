"""Round 8: hazelnut_hole. The answer box often includes a crack tail running from the hole, so it is larger
than the tight box around the hole. If a larger OWLv2 hole box contains the kept one and scores nearly as high,
keep the larger one."""
OLD = '''    selected = _rank_owl_candidates(image, detections)
    out = []'''
def new(ratio, maxsz):
    return f'''    selected = _rank_owl_candidates(image, detections)
    _ha, _wa = image.shape[:2]
    for _k, _d in enumerate(selected):
        if _d["label"] != "hazelnut_hole":
            continue
        _sc0 = max((o["score"] for o in detections if o["label"] == "hazelnut_hole" and list(o["box"]) == list(_d["box"])), default=0.0)
        _big = [o for o in detections if o["label"] == "hazelnut_hole" and list(o["box"]) != list(_d["box"])
                and _contain_frac(_d["box"], o["box"]) >= 0.90 and o["score"] >= {ratio} * _sc0
                and ((o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])) / max(_wa * _ha, 1) <= {maxsz}]
        if _big:
            _o = max(_big, key=lambda o: o["score"])
            selected[_k] = dict(_d, box=list(_o["box"]))
    out = []'''
VARIANTS = [("hole_big_90", [(OLD, new(0.90, 0.22))])]
