"""Round 1: general fixes for dev misses where OWLv2 already had the right box (rank 1, IoU >= 0.86)."""
COLOR_LO = ('"metal_nut_color":      (0.01,  0.22),', '"metal_nut_color":      (0.004,  0.22),')
SPLIT_OLD = 'min_child_ratio = 0.50 if big["score"] < 0.085 else (0.25 if big["score"] >= 0.18 else 0.35)'
VARIANTS = [
    ("v9_base", []),
    # small paint spots: lower size bound of color from 1% to 0.4% of the picture
    ("color_lo004", [COLOR_LO]),
    # split a big scratch box into children only when the children are nearly as confident as the parent
    ("split_ratio60", [(SPLIT_OLD, 'min_child_ratio = 0.60')]),
    ("split_ratio50", [(SPLIT_OLD, 'min_child_ratio = 0.50')]),
    ("split_off", [('if len(children) >= 2:\n                    to_drop.add(i)', 'if False:\n                    to_drop.add(i)')]),
]
