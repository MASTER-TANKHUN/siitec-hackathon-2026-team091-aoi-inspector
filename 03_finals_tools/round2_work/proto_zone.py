from common import *
from run_app import load_entry
_, ns = load_entry("entry")
def chipfrac(crop, blue_mask):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    S, V = hsv[..., 1], hsv[..., 2]
    bm = blue_mask(hsv.astype(np.uint8)) > 0
    vb, sb = np.median(V[bm]), np.median(S[bm])
    return ((S < 0.5 * sb) & (V < 0.85 * vb)).astype(np.float32)
for k, img in practice():
    if TYPE[k] != "back": continue
    hull, rect = ns["find_board"](img)
    crop, hh = ns["upright"](img, rect)
    m = chipfrac(crop, ns["blue_mask"]); H, W = m.shape
    prof = m[int(0.2 * H):int(0.85 * H)].mean(0)       # column profile
    print(k, TRUTH[k], " ".join(f"{prof[i:i+20].mean():.2f}" for i in range(0, W, 20)))
