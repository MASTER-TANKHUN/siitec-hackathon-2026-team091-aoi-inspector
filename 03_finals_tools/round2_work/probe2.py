"""Per-box OWLv2 detections for part prompts, drawn on a contact sheet."""
import sys
from common import *
Q = {"grille": ["a speaker grille", "a round metal mesh"], "chip": ["an integrated circuit chip", "a black chip"],
     "pot": ["a blue potentiometer", "a blue square trimmer"], "led": ["a black LED", "an LED bulb"],
     "usb": ["a micro usb port", "a silver metal usb socket"], "board": ["a blue circuit board"]}
COL = {"grille": (255, 0, 0), "chip": (0, 0, 255), "pot": (255, 255, 0), "led": (255, 0, 255), "usb": (0, 255, 255), "board": (255, 255, 255)}
o = owl(); tiles = []
for k, img in practice():
    d = o.find(img, Q, threshold=0.1)
    im = img.copy()
    for x in d:
        if x["label"] == "board" and x["score"] < 0.3: continue
        x1, y1, x2, y2 = map(int, x["box"]); cv2.rectangle(im, (x1, y1), (x2, y2), COL[x["label"]], 2)
        cv2.putText(im, f'{x["label"]} {x["score"]:.2f}', (x1, y1 + 14), 0, 0.45, COL[x["label"]], 1)
    cnt = {l: sum(1 for x in d if x["label"] == l and x["score"] > 0.2) for l in Q}
    print(k, TYPE[k], TRUTH[k], cnt, {l: [x["score"] for x in d if x["label"] == l][:4] for l in Q if l != "board"})
    cv2.putText(im, f"{k} {TRUTH[k]}", (5, 30), 0, 1, (255, 255, 255), 2); tiles.append(cv2.resize(im, (480, 360)))
cv2.imwrite(sys.argv[1], cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 20, 4)]), cv2.COLOR_RGB2BGR))
