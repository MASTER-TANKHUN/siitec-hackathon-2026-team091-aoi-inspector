"""Figures for the v8 code explainer (run from final_kit_2/round2_work).
python -X utf8 ../docs_explain/make_figs.py <v8 folder> <owl cache dir>
Uses the real rig photos, cached OWLv2 boxes, and v8's own functions. Writes docs_explain/img/*.png"""
import sys, os, pickle
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
sys.path.insert(0, ".")
import numpy as np, cv2
import common, run_app
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device="cpu")   # GPU is busy with the VisA check

ENT, CACHE = sys.argv[1], sys.argv[2]
RIG = "../real_photos/rig_20261212_1435_normal"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
os.makedirs(OUT, exist_ok=True)
prompts, ns = run_app.load_entry(ENT)
ns["print"] = lambda *a, **k: None
base = os.path.basename(os.path.normpath(ENT))


def load(shot):
    return cv2.cvtColor(cv2.imread(os.path.join(RIG, shot + ".jpg")), cv2.COLOR_BGR2RGB)


def save(name, rgb):
    cv2.imwrite(os.path.join(OUT, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def run(img, dets):
    ns["my_preprocess"](img)
    found = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in dets])
    cmds = ns["my_control"](found, {})
    return found, cmds, ns["my_draw"](img, found, [])


def crop_to(found, img, pad=40):
    if not found:
        return img
    q = np.float32(found[0]["board_poly"])
    for p in found[0]["part_polys"].values():
        q = np.vstack([q, np.float32(p)])
    x0, y0 = np.maximum(q.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(q.max(0) + pad, [img.shape[1], img.shape[0]]).astype(int)
    return img[y0:y1, x0:x1]


# 1) the four board types, each with one missing part, as my_draw shows them
for shot, tag in (("shot_003", "front"), ("shot_013", "back"), ("shot_014", "irmod"), ("shot_007", "fc75")):
    img = load(shot)
    dets = pickle.load(open(os.path.join(CACHE, f"{base}_{shot}.pkl"), "rb"))
    found, cmds, drawn = run(img, dets)
    print(shot, tag, cmds, found[0]["why"] if found else "none")
    save(f"type_{tag}.png", cv2.resize(crop_to(found, drawn), None, fx=1.0, fy=1.0))

# 2) the whole frame of 20_NG: what OWLv2 boxes look like, and the final my_draw
img = load("shot_014")
dets = pickle.load(open(os.path.join(CACHE, f"{base}_shot_014.pkl"), "rb"))
owl = img.copy()
for d in dets[:6]:
    x1, y1, x2, y2 = map(int, d["box"])
    cv2.rectangle(owl, (x1, y1), (x2, y2), (255, 140, 0), 2)
    cv2.putText(owl, f"board {d['score']:.2f}", (x1 + 3, max(14, y1 - 5)), 0, 0.5, (255, 140, 0), 1, cv2.LINE_AA)
save("owl_boxes.png", owl)
found, cmds, drawn = run(img, dets)
save("draw_full.png", drawn)
print("owl dets", [(round(d["score"], 2), [int(v) for v in d["box"]]) for d in dets[:6]])

# 3) (removed: zone overlay needs the dewarped image; the my_draw crops show the zones instead)
ns["my_preprocess"](img)
f = ns["measure"](img, dets)
z = ns["Zones"](img, f["rect"], f["flip"])
up = z.img.copy()
for name, zone in ns["ZONES"]["irmod"].items():
    sy, sx = z.zone(*zone)
    cv2.rectangle(up, (sx.start, sy.start), (sx.stop - 1, sy.stop - 1), (255, 0, 0), 2)
    cv2.putText(up, name, (sx.start + 2, sy.start + 14), 0, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
sy, sx = z.zone(0.0, 1.0, 0.0, 1.0)
cv2.rectangle(up, (sx.start, sy.start), (sx.stop - 1, sy.stop - 1), (0, 0, 0), 1)
save("zones_irmod.png", up)

# 4) the golden boards (median of good training boards), stored inside script.py as text
tiles = []
for k in ("front", "back", "irmod", "fc75"):
    g = ns["REFS"][k][:ns["GH"]]
    g = ((g - g.min()) / (np.ptp(g) + 1e-6) * 255).astype(np.uint8)
    g = cv2.resize(g, (g.shape[1] * 8, g.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
    tiles.append(np.pad(g, 6, constant_values=255))
save("golden.png", cv2.cvtColor(np.hstack(tiles), cv2.COLOR_GRAY2RGB))
pot = ns["PART_REFS"]["irmod"]["pot"]
pot = ((pot - pot.min()) / (np.ptp(pot) + 1e-6) * 255).astype(np.uint8)
save("golden_pot.png", cv2.cvtColor(cv2.resize(pot, (pot.shape[1] * 10, pot.shape[0] * 10), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB))

# 5) colour attack: simple strong blue light (R x0.30, G x0.55, B x1.0) on 20_NG
blue = np.clip(img.astype(np.float32) * np.array([0.30, 0.55, 1.0], np.float32) + np.array([0, 0, 25], np.float32), 0, 255).astype(np.uint8)
seen = ns["my_preprocess"](blue.copy())
info = ns["estimate_illum"](blue)
print("blue attack: cast", round(info["g_cast"], 2), "attack", info["attack"], "color_trust", round(info["color_trust"], 2))
owl_m = common.owl()
dets_b = owl_m.find(seen, prompts, prompts.negatives, threshold=0.05)[:50]
found_b, cmds_b, drawn_b = run(blue, dets_b)
print("blue result", cmds_b, found_b[0]["why"] if found_b else "none")
save("blue_raw.png", blue)
save("blue_seen.png", seen)
save("blue_draw.png", drawn_b)
