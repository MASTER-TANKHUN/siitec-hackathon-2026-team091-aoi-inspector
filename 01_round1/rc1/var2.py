"""Round 2: metal_nut_bent. Rank-1 bent boxes (IoU 0.7-0.94, raw 0.11-0.20) are cut on train rotations
(0028, 0055, 0058) and on dev (0126, 0128). Test the threshold and the 'scratch competes' penalty."""
TH = ('"metal_nut_bent":       0.19,', '"metal_nut_bent":       {},')
PEN = ('                sc *= 0.55\n\n        elif lbl == "metal_nut_color":', '                sc *= {}\n\n        elif lbl == "metal_nut_color":')
def th(v): return (TH[0], TH[1].format(v))
def pen(v): return (PEN[0], PEN[1].format(v))
VARIANTS = [
    ("r2_base", []),
    ("bent_th17", [th(0.17)]),
    ("bent_th15", [th(0.15)]),
    ("bent_pen80", [pen(0.80)]),
    ("bent_th17_pen80", [th(0.17), pen(0.80)]),
]
