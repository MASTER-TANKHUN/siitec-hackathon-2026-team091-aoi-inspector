"""Contest simulator with extra attacks, built on ../round2_work/aug.py (patched in memory; aug.py on disk never changes).

mode = parts joined by '+':
  clean         picture as it is (no simulator)
  contest       aug.contest_view as is: print -> card -> desk 0.15-0.85 -> rotate/tilt/scale -> light gradient -> blur -> noise -> JPEG
  white         desk as bright as the paper (the official rig has a white base, manual p.26)
  glare         bright washed-out ellipse on the card (lamp reflection), 40-90 %
  shadow        soft shadow edge across the card, 20-55 % darker
  light_mild    coloured RGB-bulb light, 40-70 % normal room light left
  light_strong  coloured RGB-bulb light, 10-30 % normal room light left
  (light_*: view i of each picture gets colour PAL[i % 7] -> use N=7 to see every colour once)
Example: make("white+light_strong")."""
import types
from pathlib import Path

AUG = Path(__file__).resolve().parents[2] / "round2_work" / "aug.py"
ANCHOR = "    out = desk * (1 - mask[..., None]) + warped * mask[..., None]\n"
DESK = "desk = np.ones((H, W, 3), np.float32) * rng.uniform(0.15, 0.85, 3)"

EXTRA = '''

PAL = [("red", (1, .15, .1)), ("green", (.15, 1, .25)), ("blue", (.15, .3, 1)), ("yellow", (1, .85, .15)),
       ("magenta", (1, .2, .9)), ("cyan", (.15, .9, 1)), ("white", (1, 1, 1))]
_k = [0]
last_colour = [None]


def _fx(out, mask, rng, fx):
    H, W = mask.shape
    ys, xs = np.nonzero(mask > 0.5)
    size = np.sqrt(len(xs))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if "glare" in fx:
        cx, cy = xs[rng.integers(len(xs))], ys[rng.integers(len(ys))]
        a, b = size * rng.uniform(0.06, 0.2), size * rng.uniform(0.04, 0.12)
        t = rng.uniform(0, np.pi)
        u = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / a
        v = (-(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)) / b
        g = np.exp(-(u * u + v * v)) * rng.uniform(0.4, 0.9) * mask
        out = out + g[..., None] * (1.0 - out)
    if "shadow" in fx:
        i = rng.integers(len(xs))
        t = rng.uniform(0, 2 * np.pi)
        d = (xx - xs[i]) * np.cos(t) + (yy - ys[i]) * np.sin(t)
        soft = size * rng.uniform(0.02, 0.12)
        sh = 1.0 / (1.0 + np.exp(-d / max(soft, 1.0)))
        out = out * (1 - (1 - rng.uniform(0.45, 0.8)) * sh)[..., None]
    if "light_mild" in fx or "light_strong" in fx:
        name, c = PAL[_k[0] % len(PAL)]; _k[0] += 1; last_colour[0] = name
        amb = rng.uniform(0.1, 0.3) if "light_strong" in fx else rng.uniform(0.4, 0.7)
        lx, ly = rng.uniform(-0.3, 1.3) * W, rng.uniform(-0.3, 1.3) * H
        fall = 1.0 / (1.0 + (np.hypot(xx - lx, yy - ly) / (0.8 * np.hypot(W, H))) ** 2)
        lit = out * (amb + (1 - amb) * fall[..., None] * np.float32(c)[None, None, :] * 1.6)
        out = lit / max(np.percentile(lit.max(2), 99), 1e-3) * 0.95          # camera auto-exposure
    return out
'''


def make(mode):
    parts = set(mode.split("+"))
    src = AUG.read_text(encoding="utf-8")
    if "white" in parts:
        assert DESK in src
        src = src.replace(DESK, "desk = np.ones((H, W, 3), np.float32) * rng.uniform(0.85, 1.0) * rng.uniform(0.97, 1.0, 3)")
    fx = sorted(parts & {"glare", "shadow", "light_mild", "light_strong"})
    if fx:
        assert ANCHOR in src
        src = src.replace(ANCHOR, ANCHOR + f"    out = _fx(out, mask, rng, {fx!r})\n")
    mod = types.ModuleType("aug_fx")
    exec(compile(src + EXTRA, f"aug[{mode}]", "exec"), mod.__dict__)
    mod.clean = parts == {"clean"}
    return mod
