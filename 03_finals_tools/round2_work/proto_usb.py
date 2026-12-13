from common import *
from run_app import load_entry
_, ns = load_entry("entry")
for k, img in practice():
    if TYPE[k] != "fc75": continue
    hull, rect = ns["find_board"](img)
    crop, hh = ns["upright"](img, rect)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    S, V = hsv[..., 1], hsv[..., 2]
    vb = np.median(V[(hsv[..., 0] > 85) & (S > 60)])
    metal = ((S < 70) & (V > 0.9 * vb)).astype(np.uint8)
    W = crop.shape[1]; s = int(0.22 * W)
    res = []
    for strip in (metal[:, :s], metal[:, -s:]):
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        res.append((round(strip.mean(), 3), round(st[1:, 4].max() / strip.size, 3) if n > 1 else 0))
    print(k, TRUTH[k], sorted(res))
