"""Save 8 simulated views of practice pictures for a mode, to look at.  python -X utf8 tools/sample.py <mode> out.jpg [first_picture=1]"""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2, fx
aug = fx.make(sys.argv[1]); first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
fs = sorted(glob.glob(str(Path(__file__).resolve().parents[2] / "round2_official" / "pictures" / "*.jpg")))
rng = np.random.default_rng(3); tiles = []
for k in range(8):
    img = cv2.cvtColor(cv2.imread(fs[(first - 1 + k) % len(fs)]), cv2.COLOR_BGR2RGB)
    v = img if aug.clean else aug.contest_view(img, rng, 1.0)
    v = cv2.resize(v, (320, 240)); cv2.putText(v, f"{Path(fs[(first - 1 + k) % len(fs)]).stem} {aug.last_colour[0] or ''}", (6, 20), 0, 0.55, (255, 0, 0), 2)
    tiles.append(v)
cv2.imwrite(sys.argv[2], cv2.cvtColor(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]), cv2.COLOR_RGB2BGR)); print("saved", sys.argv[2])
