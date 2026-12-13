"""Attack-light simulator for real rig photos (team 091). Physics from what we measured and saw:
  * neon/FROM_CLAUDE.md section 2: the lamp adds light in ONE camera channel (cross-talk <= ~12 %); extra light at the
    near card edge = 0.3-0.7 x room light (phone-light photos slop/43296-43304); the camera's other channels drop 10-30 %
  * organizer's bulb (slop/ไฟ/43257-43262 + clip Downloads/818741719.929681.mp4): frosted RGB A-bulb ~6 cm, held by hand
    beside the camera stand at about stand height; colours green, blue, violet, red/orange, white; ~0.3 s per colour
Model ("bulb"): an isotropic sphere of radius r at height h beside the card. Desk irradiance E = I cos(theta) / d^2 = I h / d^3,
with d^2 + r^2 (a 6 cm ball is not a point when it is close). Light adds per channel with the surface's own reflectance.
Strength per colour: one LED of an RGB bulb is dim, two LEDs brighter, white (phosphor) brightest.
The webcam's auto white balance / exposure lags the 0.3 s colour cycle, so the gain drop may follow the PREVIOUS colour;
a colour change during readout splits the frame (rolling shutter); a bulb near the lens edge adds veiling glare or shows up
in the frame as an out-of-focus ball (clipped white core, saturated rim).
"spot" geometry = a light held low beside the card (like the team's phone-light photos).
  attack(img_rgb, colour, rng, k=None, geom=None) -> (img_rgb, info dict)"""
import cv2
import numpy as np

PAL = {                       # camera channel response (R, G, B) of each bulb colour
    "red":     (1.00, 0.05, 0.00),
    "green":   (0.03, 1.00, 0.10),
    "blue":    (0.00, 0.08, 1.00),
    "yellow":  (1.00, 0.85, 0.05),
    "cyan":    (0.03, 0.90, 1.00),
    "magenta": (1.00, 0.08, 0.90),
    "white":   (1.00, 0.92, 0.78),
}
COLOURS = list(PAL)
K_RANGE = {1: (0.3, 1.0), 2: (0.5, 1.6), 3: (1.0, 2.5)}     # lamp / room light at the near card edge, by LEDs lit


def n_leds(colour):
    return 3 if colour == "white" else int(sum(v > 0.5 for v in PAL[colour]))


def _light_field(H, W, rng, geom):
    """irradiance map, 1.0 at the near card edge; and where the source is (image coords, height)."""
    ang = rng.uniform(0, 2 * np.pi)
    if geom == "spot":                    # phone-like: low, close, steep
        rho, h, r = rng.uniform(0.40, 0.65) * W, rng.uniform(0.08, 0.18) * W, 0.02 * W
    else:                                 # organizer's bulb: beside the stand, about stand height (camera ~0.85 W up)
        rho, h, r = rng.uniform(0.35, 0.90) * W, rng.uniform(0.30, 0.80) * W, 0.085 * W
    sx, sy = W / 2 + rho * np.cos(ang), H / 2 + rho * np.sin(ang)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    E = h / ((xx - sx) ** 2 + (yy - sy) ** 2 + h * h + r * r) ** 1.5
    near = 0.25 * W
    nx, ny = W / 2 + near * np.cos(ang), H / 2 + near * np.sin(ang)
    E_near = h / ((nx - sx) ** 2 + (ny - sy) ** 2 + h * h + r * r) ** 1.5
    return np.minimum(E / E_near, 3.0), (sx, sy, h, r, rho, ang), (xx, yy)


def attack(img, colour, rng, k=None, geom=None):
    H, W = img.shape[:2]
    geom = geom or ("bulb" if rng.random() < 0.7 else "spot")
    lo, hi = K_RANGE[n_leds(colour)]
    k = float(k if k is not None else rng.uniform(lo, hi))
    c = np.array(PAL[colour], np.float32)
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    E, (sx, sy, h, r, rho, ang), (xx, yy) = _light_field(H, W, rng, geom)
    info = {"geom": geom, "k": round(k, 2)}

    prev = COLOURS[int(rng.integers(len(COLOURS)))]          # the colour shown 0.3 s ago
    if rng.random() < 0.12:                                 # colour changed while the sensor was being read: split frame
        y0 = int(rng.uniform(0.2, 0.8) * H)
        cmap = np.empty((H, 1, 3), np.float32); cmap[:y0] = PAL[prev]; cmap[y0:] = c
        info["split"] = prev
    else:
        cmap = c[None, None, :]
    lin = lin * (1.0 + k * E[..., None] * cmap)

    awb_c = np.array(PAL[prev], np.float32) if rng.random() < 0.5 else c   # camera gains still set for the previous colour?
    a = rng.uniform(0.10, 0.30) * min(1.0, k / 0.7)
    lin = lin * (1.0 - a * (1.0 - awb_c / awb_c.max()))[None, None, :]
    info["awb"] = "prev" if awb_c is not c else "now"

    if geom == "bulb":
        Hc = 0.85 * W                                       # camera height over the desk
        if h < Hc * 0.95:
            mag = Hc / (Hc - h)                             # where the ball lands in the picture (perspective)
            bx, by = W / 2 + rho * mag * np.cos(ang), H / 2 + rho * mag * np.sin(ang)
            br = r * mag
            dist_out = max(0.0, -min(bx + br, by + br, W - bx + br, H - by + br))   # > 0: ball fully outside the frame
            if dist_out < 0.25 * W:                         # near the lens edge: veiling glare (haze of the bulb colour)
                g = rng.uniform(0.02, 0.10) * k * (1 - dist_out / (0.25 * W))
                lin = lin + g * c[None, None, :]
                info["haze"] = round(float(g), 3)
            if dist_out == 0.0 and rng.random() < 0.5:      # the ball itself in the frame, out of focus
                dd = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
                ball = np.clip(1.3 - dd / max(br, 1.0), 0, 1) ** 1.5
                ball = cv2.GaussianBlur(ball, (0, 0), max(br * 0.25, 1.0))
                lin = lin * (1 - ball[..., None]) + ball[..., None] * (0.6 * c[None, None, :] + 1.5 * ball[..., None] ** 2)
                info["ball"] = True

    out = np.clip(lin, 0, 1) ** (1 / 2.2) * 255.0
    out = np.clip(out + rng.normal(0, 1.5, out.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 93))])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), info
