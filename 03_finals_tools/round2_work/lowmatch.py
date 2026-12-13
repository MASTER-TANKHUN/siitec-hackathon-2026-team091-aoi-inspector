"""Contest views whose golden-board match is low -> saved with the board rectangle drawn."""
import sys
from common import *
from aug import contest_view
from run_app import load_entry
prompts, ns = load_entry("entry")
rng = np.random.default_rng(21); os.makedirs("lowm", exist_ok=True); n = 0; ms = []
for k, img0 in practice():
    for i in range(int(sys.argv[1])):
        img = contest_view(img0, rng, 1.0)
        dets = [d for d in owl().find(img, prompts, prompts.negatives, threshold=0.05) if d["label"] == "board"]
        best = max(dets, key=lambda d: d["score"]) if dets else None
        f = ns["measure"](img, best["box"] if best else None)
        m = f["match"] if f else 0; ms.append(m)
        if m < 0.45 and n < 12:
            v = img.copy()
            if best: x1, y1, x2, y2 = map(int, best["box"]); cv2.rectangle(v, (x1, y1), (x2, y2), (255, 140, 0), 2)
            if f: cv2.drawContours(v, [np.int32(cv2.boxPoints(f["rect"]))], -1, (255, 255, 0), 2)
            cv2.putText(v, f"{k} {f['type'] if f else '-'} {m:.2f}", (5, 20), 0, 0.6, (255, 0, 0), 2)
            cv2.imwrite(f"lowm/{n:02d}.jpg", cv2.cvtColor(v, cv2.COLOR_RGB2BGR)); n += 1
ms = np.array(ms); print("match<0.45:", (ms < 0.45).mean(), " <0.25:", (ms < 0.25).mean(), "n", len(ms))
