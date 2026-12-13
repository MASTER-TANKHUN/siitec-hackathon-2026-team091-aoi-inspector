"""Shared bits for round-2 work: load the official Owl + app parsers without editing round2_official."""
import sys, glob, os
from pathlib import Path
OFF = Path(__file__).resolve().parent.parent / "round2_official"
sys.path.insert(0, str(OFF))
import numpy as np, cv2
import siitec_io as sio

# expected light per practice picture (read by eye from the 20 pictures)
TRUTH = {"01": "ic", "02": "ok", "03": "ir", "04": "ok", "05": "ok", "06": "grille", "07": "grille", "08": "ok",
         "09": "usb", "10": "grille", "11": "ok", "12": "grille", "13": "ok", "14": "ok", "15": "usb", "16": "ok",
         "17": "usb", "18": "grille", "19": "usb", "20": "ir"}
TYPE = {"01": "back", "02": "back", "03": "irmod", "04": "fc75", "05": "front", "06": "front", "07": "front", "08": "irmod",
        "09": "fc75", "10": "front", "11": "fc75", "12": "front", "13": "irmod", "14": "front", "15": "fc75", "16": "front",
        "17": "fc75", "18": "front", "19": "fc75", "20": "irmod"}

def practice():
    for f in sorted(glob.glob(str(OFF / "pictures" / "*.jpg"))):
        yield os.path.basename(f)[:2], cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)

_owl = None
def owl():
    global _owl
    if _owl is None: _owl = sio.load_owl()
    return _owl
