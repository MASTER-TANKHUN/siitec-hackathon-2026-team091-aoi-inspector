"""Can OWLv2 tell the 4 board types apart? best score per type prompt (whole picture)."""
from common import *
Q = {"front": ["an ultrasonic sensor", "an ultrasonic distance sensor with two round transducers"],
     "back": ["the back of a circuit board with three chips", "a circuit board with chips"],
     "irmod": ["an infrared sensor module", "an infrared obstacle sensor with LEDs"],
     "fc75": ["a lithium battery charger module", "a square circuit board with a micro usb port"]}
o = owl(); ok = 0
for k, img in practice():
    d = o.find(img, Q, threshold=0.0, per_class=1)
    s = {l: max([x["score"] for x in d if x["label"] == l] or [0]) for l in Q}
    p = max(s, key=s.get); ok += p == TYPE[k]
    print(k, TYPE[k].ljust(6), p.ljust(6), " ".join(f"{l}={v:.2f}" for l, v in s.items()))
print("type acc", ok, "/ 20")
