"""Round 4: checked on train5 + dev5.
Small scratches exist (< 1% of the picture): lower the scratch size bound."""
SC = '"metal_nut_scratch":    (0.021,  0.38),'
def sc(lo): return (SC, f'"metal_nut_scratch":    ({lo},  0.38),')
VARIANTS = [
    ("r3_base", []),
    ("scratch_lo010", [sc(0.010)]),
    ("scratch_lo005", [sc(0.005)]),
    ("scratch_lo002", [sc(0.002)]),
]
