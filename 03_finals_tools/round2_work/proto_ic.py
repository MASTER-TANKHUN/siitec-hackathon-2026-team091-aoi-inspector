from common import *
from run_app import load_entry
_, ns = load_entry("entry")
for k, img in practice():
    if TYPE[k] not in ("back", "irmod", "front"): continue
    hull, rect = ns["find_board"](img)
    crop, hh = ns["upright"](img, rect)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    S, V = hsv[..., 1], hsv[..., 2]
    bm = ns["blue_mask"](hsv.astype(np.uint8)) > 0
    vb, sb = np.median(V[bm]), np.median(S[bm])
    out = []
    for name, m in [("gray", (S < 0.45 * sb) & (V < 0.8 * vb)), ("dark", (V < 0.55 * vb))]:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        A = m.size
        out.append((name, [round(x / A, 3) for x in sorted(st[1:, 4], reverse=True)[:4]]))
    print(k, TYPE[k], TRUTH[k], int(vb), int(sb), out)
