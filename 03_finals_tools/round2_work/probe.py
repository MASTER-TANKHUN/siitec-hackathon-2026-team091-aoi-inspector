"""Best OWLv2 score per prompt per practice picture (prompts scored on their own, like one [label] each)."""
from common import *
P = ["a circuit board", "a blue circuit board", "an ultrasonic sensor", "a round metal mesh", "a speaker grille",
     "a metal mesh grille", "a white plastic disc", "a black chip", "an integrated circuit chip", "a microchip",
     "a blue potentiometer", "a trimpot", "an infrared LED", "a black LED", "a clear LED", "a light emitting diode",
     "a micro usb port", "a usb connector", "a metal connector", "a crystal oscillator", "a pin header"]
o = owl()
print("pic type  truth  " + " ".join(f"{i:>4d}" for i in range(len(P))))
for k, img in practice():
    d = o.find(img, {p: [p] for p in P}, threshold=0.0, per_class=3)
    best = {p: max([x["score"] for x in d if x["label"] == p] or [0]) for p in P}
    print(f"{k}  {TYPE[k]:6s} {TRUTH[k]:6s} " + " ".join(f"{best[p]:.2f}" for p in P))
for i, p in enumerate(P): print(i, p)
