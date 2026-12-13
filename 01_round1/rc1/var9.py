"""Round 9: rim_score cutoff for broken_large. Smallest rim_score among train+dev broken_large pictures is 40.4,
right at the 40.0 cutoff; new broken_large pictures below 40 lose 70% of their score."""
A = ('            if info["rim_score"] < 40.0:\n                sc *= 0.30', '            if info["rim_score"] < {}:\n                sc *= 0.30')
def a(v): return (A[0], A[1].format(v))
VARIANTS = [("rim_35", [a(35.0)])]
