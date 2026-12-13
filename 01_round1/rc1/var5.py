"""Combined plateau thresholds from the train5+dev5 scan (scan_th.jsonl)."""
def T(c, old, new): return (f'    "{c}":' + " " * (22 - len(c) - 3 + 2) + f'{old},', f'    "{c}": {new},')
BASE = [T("bottle_broken_large", 0.19, 0.2185), T("bottle_contamination", 0.33, 0.231),
        T("hazelnut_print", 0.66, 0.462), T("metal_nut_scratch", 0.07, 0.0595)]
VARIANTS = [("comb4", BASE)]
