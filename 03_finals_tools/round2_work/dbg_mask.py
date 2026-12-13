import sys
from common import *
from run_app import load_entry
_, ns = load_entry("entry")
out = []
for f in sys.argv[2:]:
    img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    ph = ns["photo_region"](hsv); bm = ns["blue_mask"](hsv)
    b = ns["find_board"](img)
    v = img.copy()
    if ph is not None: v[ph == 0] //= 3
    v[bm > 0] = (255, 0, 255)
    if b: cv2.drawContours(v, [np.int32(cv2.boxPoints(b[1]))], -1, (255, 255, 0), 2)
    out.append(cv2.resize(v, (400, 300)))
out += [np.zeros_like(out[0])] * (-len(out) % 2)
cv2.imwrite(sys.argv[1], cv2.cvtColor(np.vstack([np.hstack(out[i:i + 2]) for i in range(0, len(out), 2)]), cv2.COLOR_RGB2BGR))
