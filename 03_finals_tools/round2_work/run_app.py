"""Run a round-2 entry (prompts.txt + script.py) on pictures exactly like the official app's loop:
my_preprocess -> owl.find(prompts, negatives, DETECT_MIN)[:MAX_DETECTIONS] -> my_filter -> my_control."""
import sys, time
from common import *
import siitec_app as app

COLOR = {"ok": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}

def load_entry(folder):
    folder = Path(folder)
    prompts, perr = app.parse_prompts((folder / "prompts.txt").read_text(encoding="utf-8"))
    assert not perr, perr
    ns = {"np": np, "cv2": cv2, "time": time, "print": print, "__name__": "script"}
    exec(compile((folder / "script.py").read_text(encoding="utf-8"), "<script>", "exec"), ns)
    return prompts, ns

def run_one(prompts, ns, img, sensors=None):
    seen, offset = img, None
    if "my_preprocess" in ns:
        out = ns["my_preprocess"](img.copy())
        if isinstance(out, tuple): seen, offset = out[0], (out[1], out[2])
        else: seen = out
        if seen.ndim == 2: seen = cv2.cvtColor(seen, cv2.COLOR_GRAY2RGB)
    dets = owl().find(seen, prompts, prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        if offset is not None: d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
        elif seen.shape[:2] != img.shape[:2]:
            sx, sy = img.shape[1] / seen.shape[1], img.shape[0] / seen.shape[0]
            d["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    found = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in dets])
    cmds = ns["my_control"](found, sensors or {})
    return found, [cmds] if isinstance(cmds, str) else list(cmds or [])

def verdict(cmds):
    rgb = [c for c in cmds if c.startswith("RGB")]
    red = [c for c in cmds if c.startswith("LED R")]
    for k, v in COLOR.items():
        if rgb and rgb[-1] == v: return k if (k == "ok") == (bool(red) and red[-1] == "LED R 0") else "bad-red"
    return "none"

if __name__ == "__main__":
    prompts, ns = load_entry(sys.argv[1])
    ok = 0
    for k, img in practice():
        found, cmds = run_one(prompts, ns, img)
        v = verdict(cmds); ok += v == TRUTH[k]
        print(k, TRUTH[k].ljust(6), v.ljust(6), "OK " if v == TRUTH[k] else "XX ", cmds, (found[0].get("why", "") if found else ""))
    print(f"practice {ok}/20")
