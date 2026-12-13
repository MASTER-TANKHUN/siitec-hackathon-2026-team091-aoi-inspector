"""Harsher real-world finals attack simulator (keeps tools/fx.py completely unchanged!).

Supports all modes from tools/fx.py PLUS new harsh modes (joined by '+'):
  light_mono   pure saturated RGB LED with only 0-5% room ambient (7 colours: PAL_PURE[i % 7])
  flare        bulb-in-frame lens flare: bright clipped orb + colored veiling haze (with light_*)
  rolling      CMOS rolling-shutter two-color split frame (top colour A, bottom colour B)
  awb_lag      webcam auto-white-balance lagging behind previous bulb colour (extreme cross-channel cast)
  wood         textured wood-grain desk background
  hand         skin-tone fingers overlapping one corner/edge of the card
  clip_edge    card shifted partly off the camera edge (1-2 borders clipped)
  dim          very low light (0.25-0.45x brightness + high-ISO sensor noise)
  spotlight    localized coloured RGB spotlight hitting one side of the card on a wood desk (matches real room photos!)
  real_spot    Claude's measured frosted-bulb model: single-channel R/G/B/white lamp at 0.5-2 card lengths, cos/d^2 falloff, lamp/room 0.35-2.0 + 0-30% AWB drop on other channels!
  harsh_suite  cycles 7 real-world hazards deterministically (use N=7):
                 0: light_mono(red)   1: light_mono(green)   2: light_mono(blue)
                 3: light_strong+flare  4: rolling  5: spotlight+wood  6: awb_lag+hand+clip_edge+dim
"""
import types
from pathlib import Path

AUG = Path(__file__).resolve().parents[2] / "round2_work" / "aug.py"
ANCHOR = "    out = desk * (1 - mask[..., None]) + warped * mask[..., None]\n"
DESK = "desk = np.ones((H, W, 3), np.float32) * rng.uniform(0.15, 0.85, 3)"

EXTRA_HARSH = '''

PAL = [("red", (1.0, .15, .10)), ("green", (.15, 1.0, .25)), ("blue", (.15, .30, 1.0)),
       ("yellow", (1.0, .85, .15)), ("magenta", (1.0, .20, .90)), ("cyan", (.15, .90, 1.0)), ("white", (1.0, 1.0, 1.0))]
PAL_PURE = [("red", (1.0, .025, .015)), ("green", (.025, 1.0, .035)), ("blue", (.015, .035, 1.0)),
            ("yellow", (1.0, .88, .020)), ("magenta", (1.0, .025, .92)), ("cyan", (.020, .92, 1.0)), ("white", (1.0, 1.0, 1.0))]
_k = [0]
last_colour = [None]


def _make_wood(H, W, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, np.pi)
    u = xx * np.cos(ang) + yy * np.sin(ang)
    v = -xx * np.sin(ang) + yy * np.cos(ang)
    grain = 0.5 + 0.35 * np.sin(u * rng.uniform(0.06, 0.14) + 3.0 * np.sin(v * 0.015)) + 0.15 * np.sin(u * 0.35)
    base = np.array([rng.uniform(0.42, 0.68), rng.uniform(0.28, 0.48), rng.uniform(0.16, 0.32)], np.float32)
    return np.clip(base[None, None, :] * (0.75 + 0.45 * grain[..., None]), 0.05, 0.95)


def _fx_harsh(out, mask, rng, fx):
    H, W = mask.shape
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) < 20:
        return out
    size = np.sqrt(len(xs))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    active = set(fx)
    forced_col = None

    if "harsh_suite" in active:
        idx = _k[0] % 7
        _k[0] += 1
        if idx == 0:
            active.add("light_mono"); forced_col = PAL_PURE[0]
            last_colour[0] = "mono_red"
        elif idx == 1:
            active.add("light_mono"); forced_col = PAL_PURE[1]
            last_colour[0] = "mono_green"
        elif idx == 2:
            active.add("light_mono"); forced_col = PAL_PURE[2]
            last_colour[0] = "mono_blue"
        elif idx == 3:
            active.update(["light_strong", "flare"])
            forced_col = PAL[int(rng.integers(0, 6))]
            last_colour[0] = "flare"
        elif idx == 4:
            active.add("rolling")
            last_colour[0] = "rolling"
        elif idx == 5:
            active.update(["spotlight", "wood", "hand"])
            last_colour[0] = "spotlight"
        else:
            active.update(["awb_lag", "wood", "clip_edge", "dim"])
            last_colour[0] = "awb_wood_dim"

    if "wood" in active:
        wood = _make_wood(H, W, rng)
        out = wood * (1 - mask[..., None]) + out * mask[..., None]

    if "clip_edge" in active:
        # Shift card partly out of view (15-24% shift toward one edge, keeping board mostly visible)
        dx = int(rng.choice([-1, 1]) * rng.uniform(0.14, 0.22) * W)
        dy = int(rng.choice([-1, 1]) * rng.uniform(0.10, 0.18) * H)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        bg = tuple(float(x) for x in np.median(out[mask < 0.2], axis=0)) if (mask < 0.2).any() else (0.7, 0.7, 0.7)
        out = cv2.warpAffine(out, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        mask = cv2.warpAffine(mask, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ys, xs = np.nonzero(mask > 0.5)
        if len(xs) < 20:
            return out
        size = np.sqrt(len(xs))

    if "hand" in active:
        # Draw 1-2 skin-tone fingers entering from nearest card corner (without covering center PCB)
        corners = [(xs.min(), ys.min()), (xs.max(), ys.min()), (xs.min(), ys.max()), (xs.max(), ys.max())]
        cx, cy = corners[int(rng.integers(0, 4))]
        skin = np.array([rng.uniform(0.68, 0.85), rng.uniform(0.48, 0.64), rng.uniform(0.36, 0.52)], np.float32)
        for fi in range(2):
            ang = np.arctan2(H * 0.5 - cy, W * 0.5 - cx) + (fi - 0.5) * 0.35
            fx0 = cx - np.cos(ang) * size * 0.20
            fy0 = cy - np.sin(ang) * size * 0.20
            fx1 = cx + np.cos(ang) * size * 0.12
            fy1 = cy + np.sin(ang) * size * 0.12
            fmask = np.zeros((H, W), np.float32)
            cv2.line(fmask, (int(fx0), int(fy0)), (int(fx1), int(fy1)), 1.0, max(12, int(size * 0.08)))
            fmask = cv2.GaussianBlur(fmask, (7, 7), 1.5)
            out = out * (1 - fmask[..., None]) + skin[None, None, :] * fmask[..., None]

    if "glare" in active:
        cx, cy = xs[rng.integers(len(xs))], ys[rng.integers(len(ys))]
        a, b = size * rng.uniform(0.06, 0.22), size * rng.uniform(0.04, 0.13)
        t = rng.uniform(0, np.pi)
        u = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / a
        v = (-(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)) / b
        g = np.exp(-(u * u + v * v)) * rng.uniform(0.45, 0.92) * mask
        out = out + g[..., None] * (1.0 - out)

    if "shadow" in active:
        i = rng.integers(len(xs))
        t = rng.uniform(0, 2 * np.pi)
        d = (xx - xs[i]) * np.cos(t) + (yy - ys[i]) * np.sin(t)
        soft = size * rng.uniform(0.02, 0.12)
        sh = 1.0 / (1.0 + np.exp(-d / max(soft, 1.0)))
        out = out * (1 - (1 - rng.uniform(0.45, 0.80)) * sh)[..., None]

    if "rolling" in active:
        i1 = int(rng.integers(0, 6))
        i2 = (i1 + int(rng.integers(1, 6))) % 6
        c1 = np.float32(PAL[i1][1])
        c2 = np.float32(PAL[i2][1])
        if last_colour[0] is None or "harsh_suite" not in fx:
            last_colour[0] = f"{PAL[i1][0]}/{PAL[i2][0]}"
        amb = rng.uniform(0.10, 0.25)
        y_split = rng.uniform(0.28, 0.72) * H
        alpha = 1.0 / (1.0 + np.exp(-(yy - y_split) / rng.uniform(8.0, 25.0)))
        c_field = (1.0 - alpha[..., None]) * c1[None, None, :] + alpha[..., None] * c2[None, None, :]
        lit = out * (amb + (1.0 - amb) * c_field * 1.5)
        out = lit / max(np.percentile(lit.max(2), 99), 1e-3) * 0.95
    elif "real_spot" in active:
        # Measured frosted A-bulb physics (FROM_CLAUDE.md): single-channel R/G/B or white lamp at 0.5-2 card lengths,
        # cos(theta)/d^2 irradiance falloff, lamp/room 0.35-2.0 at near card edge, + 0-30% camera AWB drop on other channels
        ch_pal = [("red", (1.0, 0.05, 0.03)), ("green", (0.04, 1.0, 0.05)), ("blue", (0.03, 0.05, 1.0)), ("white", (1.0, 1.0, 1.0))]
        name, c = ch_pal[_k[0] % 4]; _k[0] += 1; last_colour[0] = "rspot_" + name
        cx_c, cy_c = float(xs.mean()), float(ys.mean())
        ang = rng.uniform(0, 2 * np.pi)
        dist_card = size * rng.uniform(0.55, 1.8)
        sx, sy = cx_c + np.cos(ang) * dist_card, cy_c + np.sin(ang) * dist_card
        h_lamp = size * rng.uniform(0.35, 0.9)  # lamp height above desk
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2 + h_lamp ** 2
        irr = h_lamp / (d2 ** 1.5)
        # Normalize irradiance so near edge of card has lamp/room = strength in [0.35, 2.0]
        near_x = cx_c + np.cos(ang) * 0.45 * size
        near_y = cy_c + np.sin(ang) * 0.45 * size
        irr_near = h_lamp / (((near_x - sx) ** 2 + (near_y - sy) ** 2 + h_lamp ** 2) ** 1.5)
        strength = rng.uniform(0.35, 2.0)
        lamp_field = (irr / max(irr_near, 1e-9)) * strength
        # Global AWB reaction: other channels drop 0-30%
        c_arr = np.float32(c)
        awb = np.ones(3, np.float32)
        if name != "white":
            dom = int(np.argmax(c_arr))
            for ch_i in range(3):
                if ch_i != dom:
                    awb[ch_i] = rng.uniform(0.70, 0.95)
        lit = out * (1.0 + lamp_field[..., None] * c_arr[None, None, :]) * awb[None, None, :]
        p99 = float(np.percentile(lit.max(2), 99))
        if p99 > 0.95:
            lit = lit / p99 * 0.95
        out = np.clip(lit, 0.0, 1.0)
    elif "spotlight" in active:
        # Localized coloured RGB spotlight hitting one edge of the card (steep gradient across card, normal desk outside!)
        name, c = PAL[int(rng.integers(0, 6))]
        if last_colour[0] is None or "harsh_suite" not in fx:
            last_colour[0] = "spot_" + name
        cx_c, cy_c = float(xs.mean()), float(ys.mean())
        ang = rng.uniform(0, 2 * np.pi)
        sx = cx_c + np.cos(ang) * size * rng.uniform(0.45, 0.75)
        sy = cy_c + np.sin(ang) * size * rng.uniform(0.45, 0.75)
        r_sp = np.hypot(xx - sx, yy - sy) / max(size * rng.uniform(0.65, 1.05), 30.0)
        beam = np.exp(-(r_sp ** 2))
        # Additive+multiplicative spotlight: strong saturated glow on one side of card, room white elsewhere
        lit = out * (0.75 + 1.35 * beam[..., None] * np.float32(c)[None, None, :]) + 0.14 * beam[..., None] * np.float32(c)[None, None, :]
        out = np.clip(lit / max(np.percentile(lit.max(2), 99.5), 1.0) * 0.96, 0.0, 1.0)
    elif "awb_lag" in active:
        i_prev = int(rng.integers(0, 6))
        i_curr = (i_prev + int(rng.integers(1, 6))) % 6
        if last_colour[0] is None or "harsh_suite" not in fx:
            last_colour[0] = f"awb_{PAL[i_curr][0]}"
        c_prev = np.float32(PAL[i_prev][1])
        c_curr = np.float32(PAL[i_curr][1])
        # Camera still applies partial inverse AWB of previous colour while illuminated by current colour
        awb_gain = 1.0 / np.maximum(0.35 + 0.65 * c_prev, 0.25)
        amb = rng.uniform(0.15, 0.35)
        lx, ly = rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.2, 1.2) * H
        fall = 1.0 / (1.0 + (np.hypot(xx - lx, yy - ly) / (0.85 * np.hypot(W, H))) ** 2)
        lit = out * (amb + (1.0 - amb) * fall[..., None] * c_curr[None, None, :] * 1.5) * awb_gain[None, None, :]
        out = np.clip(lit / max(np.percentile(lit.max(2), 99), 1e-3) * 0.95, 0.0, 1.0)
    elif "light_mono" in active or "light_strong" in active or "light_mild" in active:
        if forced_col is not None:
            name, c = forced_col
        elif "light_mono" in active:
            name, c = PAL_PURE[_k[0] % len(PAL_PURE)]; _k[0] += 1; last_colour[0] = name
        else:
            name, c = PAL[_k[0] % len(PAL)]; _k[0] += 1; last_colour[0] = name
        if "light_mono" in active:
            amb = rng.uniform(0.005, 0.05)  # 0.5% to 5% room light ONLY!
        elif "light_strong" in active:
            amb = rng.uniform(0.10, 0.30)
        else:
            amb = rng.uniform(0.40, 0.70)
        lx, ly = rng.uniform(-0.3, 1.3) * W, rng.uniform(-0.3, 1.3) * H
        fall = 1.0 / (1.0 + (np.hypot(xx - lx, yy - ly) / (0.8 * np.hypot(W, H))) ** 2)
        lit = out * (amb + (1 - amb) * fall[..., None] * np.float32(c)[None, None, :] * 1.6)
        out = lit / max(np.percentile(lit.max(2), 99), 1e-3) * 0.95
        if "flare" in active:
            # Bulb orb clipped white in one corner + broad colored veiling haze across lens
            bx = rng.choice([rng.uniform(0.03, 0.14), rng.uniform(0.86, 0.97)]) * W
            by = rng.choice([rng.uniform(0.03, 0.14), rng.uniform(0.86, 0.97)]) * H
            r = np.hypot(xx - bx, yy - by)
            orb = np.exp(-(r / (0.07 * max(H, W))) ** 2) * 1.5
            haze = np.exp(-(r / (0.65 * max(H, W))) ** 2) * rng.uniform(0.18, 0.35)
            out = np.clip(out + haze[..., None] * np.float32(c)[None, None, :] + orb[..., None], 0.0, 1.0)
    elif "flare" in active:
        name, c = PAL[int(rng.integers(0, 6))]
        if last_colour[0] is None:
            last_colour[0] = "flare_" + name
        bx = rng.choice([rng.uniform(0.03, 0.14), rng.uniform(0.86, 0.97)]) * W
        by = rng.choice([rng.uniform(0.03, 0.14), rng.uniform(0.86, 0.97)]) * H
        r = np.hypot(xx - bx, yy - by)
        orb = np.exp(-(r / (0.07 * max(H, W))) ** 2) * 1.5
        haze = np.exp(-(r / (0.65 * max(H, W))) ** 2) * rng.uniform(0.20, 0.38)
        out = np.clip(out + haze[..., None] * np.float32(c)[None, None, :] + orb[..., None], 0.0, 1.0)

    if "dim" in active:
        out = np.clip(out * rng.uniform(0.28, 0.45) + rng.normal(0, 0.025, out.shape).astype(np.float32), 0.0, 1.0)

    return np.clip(out, 0.0, 1.0)
'''


def make(mode):
    parts = set(mode.split("+"))
    src = AUG.read_text(encoding="utf-8")
    if "white" in parts:
        assert DESK in src
        src = src.replace(DESK, "desk = np.ones((H, W, 3), np.float32) * rng.uniform(0.85, 1.0) * rng.uniform(0.97, 1.0, 3)")
    fx_keys = sorted(parts & {"glare", "shadow", "light_mild", "light_strong", "light_mono",
                              "flare", "rolling", "awb_lag", "wood", "hand", "clip_edge", "dim", "spotlight", "real_spot", "harsh_suite"})
    if fx_keys:
        assert ANCHOR in src
        src = src.replace(ANCHOR, ANCHOR + f"    out = _fx_harsh(out, mask, rng, {fx_keys!r})\n")
    mod = types.ModuleType("aug_fx_harsh")
    exec(compile(src + EXTRA_HARSH, f"aug_harsh[{mode}]", "exec"), mod.__dict__)
    mod.clean = parts == {"clean"}
    return mod
