"""Make hard-case copies of a labelled folder for the test table (lighting, blur, angle, partial view, occlusion, clutter).

  python -X utf8 -m hw.perturb IMGS OUT        -> OUT/*.jpg + OUT/labels.json (truth + condition)
Then: python -X utf8 -m hw.pipeline folder OUT ... ; python -X utf8 -m hw.testtable logs/x.csv
"""
import json, random, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .pipeline import read_labels


def conditions(img, rng):
    w, h = img.size
    yield "normal", img
    yield "dark", ImageEnhance.Brightness(img).enhance(0.55)
    yield "bright", ImageEnhance.Brightness(img).enhance(1.45)
    yield "low_contrast", ImageEnhance.Contrast(img).enhance(0.6)
    yield "blur", img.filter(ImageFilter.GaussianBlur(2.5))
    yield "angle_15", img.rotate(15, resample=Image.BILINEAR, fillcolor=(30, 30, 30))
    side = rng.choice(["l", "r", "t", "b"])                  # part partly out of frame
    c = int(0.22 * (w if side in "lr" else h))
    box = {"l": (c, 0, w, h), "r": (0, 0, w - c, h), "t": (0, c, w, h), "b": (0, 0, w, h - c)}[side]
    yield "partial", img.crop(box).resize((w, h))
    occ = img.copy(); a = np.asarray(occ).copy()             # shadow / hand over part of the picture
    x, y = rng.randrange(w // 2), rng.randrange(h // 2)
    a[y:y + h // 4, x:x + w // 4] = (a[y:y + h // 4, x:x + w // 4] * 0.35).astype(np.uint8)
    yield "shadow", Image.fromarray(a)
    cl = np.asarray(img).copy()                              # clutter near the border
    for _ in range(6):
        bw, bh = rng.randrange(w // 12, w // 5), rng.randrange(h // 12, h // 5)
        x = rng.choice([rng.randrange(0, w // 8), rng.randrange(w - w // 8 - bw, w - bw)])
        y = rng.randrange(0, h - bh)
        cl[y:y + bh, x:x + bw] = [rng.randrange(256) for _ in range(3)]
    yield "clutter", Image.fromarray(cl)


def main(src, out, seed=0):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels, rng, rows = read_labels(src), random.Random(seed), []
    for p in sorted(q for q in src.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png")):
        img = Image.open(p).convert("RGB")
        truth = labels.get(p.name, {}).get("truth", "")
        for cond, im in conditions(img, rng):
            name = f"{p.stem}__{cond}.jpg"
            im.save(out / name, quality=92)
            rows.append({"file": name, "truth": truth, "condition": cond})
    (out / "labels.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} pictures -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
