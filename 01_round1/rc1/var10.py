"""Round 10: broken_small evidence cutoff p_box < 25 -> x0.25. Lowest p_box among train+dev broken_small answer
boxes (outside the tiny-chip rule) is 27.9, close to the cutoff."""
A = ('        elif lbl == "bottle_broken_small":\n            if p_box < 25.0 or rel < 0.45:', '        elif lbl == "bottle_broken_small":\n            if p_box < {} or rel < 0.45:')
def a(v): return (A[0], A[1].format(v))
VARIANTS = [("small_pbox20", [a(20.0)])]
