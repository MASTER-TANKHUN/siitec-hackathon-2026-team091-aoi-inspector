"""Golden-template signatures: upright board -> coarse z-normalised gray grid; compare under 4 flips."""
import cv2, numpy as np

GW, GH = 32, 12


def _z(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def signature(crop, blue=None):
    """gray grid (top half) + blue-board grid (bottom half), each z-normalised"""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = _z(cv2.resize(g, (GW, GH), interpolation=cv2.INTER_AREA))
    if blue is None:
        return s
    b = _z(cv2.resize(blue.astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA))
    return np.vstack([s, b])


FLIPS = {"id": lambda a: a, "r180": lambda a: a[::-1, ::-1], "lr": lambda a: a[:, ::-1], "ud": lambda a: a[::-1, :]}


def match(sig, templates):
    """-> [(score, type, flip)] best first; score = correlation (-1..1)"""
    out = []
    for t, ref in templates.items():
        for fn, f in FLIPS.items():
            h = sig.shape[0] // 2 if sig.shape[0] > GH else sig.shape[0]
            a, r = f(sig[:h]), f(sig[h:]) if sig.shape[0] > GH else None
            sc = (a * ref[:h]).mean() if r is None else 0.5 * (a * ref[:h]).mean() + 0.5 * (r * ref[h:]).mean()
            out.append((float(sc), t, fn))
    return sorted(out, reverse=True)


def encode(sig):
    q = np.clip(np.round((sig + 2.5) / 5 * 35), 0, 35).astype(int)
    return "".join("0123456789abcdefghijklmnopqrstuvwxyz"[v] for v in q.ravel())


def decode(s):
    q = np.array(["0123456789abcdefghijklmnopqrstuvwxyz".index(c) for c in s], np.float32).reshape(-1, GW)
    sig = q / 35 * 5 - 2.5
    return np.vstack([_z(sig[i:i + GH]) for i in range(0, sig.shape[0], GH)])
