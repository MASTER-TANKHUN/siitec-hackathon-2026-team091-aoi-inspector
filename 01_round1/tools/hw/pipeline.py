"""Main path: picture -> model -> validator -> command -> board, one CSV row per picture with stage timings.

  python -X utf8 -m hw.pipeline folder IMGS --model fake --device sim --log logs/run.csv
  python -X utf8 -m hw.pipeline folder IMGS --model owl --prompts P.txt --script S.py --category bottle --device COM3
  python -X utf8 -m hw.pipeline camera 0 --model owl ... --device COM3 --condition lamp_on
     camera keys: g = good part (truth PASS), d = defect (truth REJECT), space = unknown truth, q = quit

IMGS/labels.json (optional): [{"file", "truth": "PASS"|"REJECT", "condition"}] or the organizer format
({"images": [{"file", "boxes", ...}]}: boxes -> REJECT, none -> PASS).
"""
import argparse, csv, json, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

from .decision import Decision, Policy, Verdict, decide_boxes, to_command
from .device import Device, SerialLink, SimLink

FIELDS = ["time", "source", "file", "truth", "condition", "decision", "reason", "top_label", "top_score", "n_boxes",
          "t_capture_ms", "t_model_ms", "t_decide_ms", "t_device_ms", "t_total_ms", "cmd", "ack", "attempts", "device_ok", "error"]


def open_device(spec, **kw):
    if spec in (None, "", "none"):
        return None
    return Device(SimLink() if spec == "sim" else SerialLink(spec), **kw)


def step(image, model, policy, dev, meta, t_capture_ms=0.0):
    """One part through the whole path. Never raises: every failure is a REVIEW row with the reason."""
    t0 = time.perf_counter()
    try:
        dets = model(image)
        err = ""
    except Exception as e:                                   # model crash -> a person checks the part
        dets, err = None, f"model error: {type(e).__name__}: {e}"[:120]
    t1 = time.perf_counter()
    v = Verdict(Decision.REVIEW, err) if err else decide_boxes(dets, policy)
    t2 = time.perf_counter()
    cmd, ack, attempts, ok, derr = to_command(v.decision), "", 0, "", ""
    if dev is not None:
        r = dev.send(cmd)
        ack = r.reply.info if r.reply else ""
        attempts, ok, derr = r.attempts, int(r.ok), r.error
    t3 = time.perf_counter()
    return {"time": datetime.now().isoformat(timespec="milliseconds"), **meta,
            "decision": v.decision.value, "reason": v.reason, "top_label": v.top_label,
            "top_score": "" if v.top_score != v.top_score else round(v.top_score, 4), "n_boxes": v.n_boxes,
            "t_capture_ms": round(t_capture_ms, 1), "t_model_ms": round((t1 - t0) * 1000, 1),
            "t_decide_ms": round((t2 - t1) * 1000, 2), "t_device_ms": round((t3 - t2) * 1000, 1),
            "t_total_ms": round(t_capture_ms + (t3 - t0) * 1000, 1),
            "cmd": cmd, "ack": ack, "attempts": attempts, "device_ok": ok, "error": err or derr}


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, FIELDS)
        if new:
            self.w.writeheader()

    def add(self, row):
        self.w.writerow({k: row.get(k, "") for k in FIELDS})
        self.f.flush()                                       # a crash later keeps every row already written

    def close(self):
        self.f.close()


def read_labels(folder):
    f = Path(folder) / "labels.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(d, dict) and "images" in d:                  # organizer format
        return {r["file"]: {"truth": "REJECT" if r.get("boxes") else "PASS", "condition": r.get("condition", r.get("category", ""))}
                for r in d["images"]}
    return {r["file"]: {"truth": r.get("truth", ""), "condition": r.get("condition", "")} for r in d}


def run_folder(folder, model, policy, device="sim", log_path="logs/run.csv"):
    from PIL import Image
    folder = Path(folder)
    labels = read_labels(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    dev, log, rows = open_device(device), Log(log_path), []
    try:
        for p in files:
            t = time.perf_counter()
            img = np.asarray(Image.open(p).convert("RGB"))
            cap = (time.perf_counter() - t) * 1000
            lab = labels.get(p.name, {})
            row = step(img, model, policy, dev, {"source": "folder", "file": p.name, "truth": lab.get("truth", ""),
                                                  "condition": lab.get("condition", "")}, cap)
            log.add(row)
            rows.append(row)
    finally:
        log.close()
    return rows


def run_camera(index, model, policy, device, log_path, condition="", save_dir="captures"):
    import cv2
    cam = cv2.VideoCapture(index)
    if not cam.isOpened():
        sys.exit(f"camera {index} not found")
    dev, log = open_device(device), Log(log_path)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    colors = {"PASS": (0, 200, 0), "REJECT": (0, 0, 255), "REVIEW": (0, 200, 255)}
    last = None
    try:
        while True:
            t = time.perf_counter()
            ok, frame = cam.read()
            if not ok:
                print("camera read failed"); break
            cap = (time.perf_counter() - t) * 1000
            show = frame.copy()
            if last:
                cv2.putText(show, f"{last['decision']}  {last['reason'][:50]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[last["decision"]], 2)
            cv2.putText(show, "g=good d=defect space=unknown q=quit", (10, show.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("sorter", show)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k not in (ord("g"), ord("d"), ord(" ")):
                continue
            name = datetime.now().strftime("%H%M%S_%f")[:-3] + ".jpg"
            cv2.imwrite(str(Path(save_dir) / name), frame)
            truth = {ord("g"): "PASS", ord("d"): "REJECT"}.get(k, "")
            last = step(frame[:, :, ::-1].copy(), model, policy, dev, {"source": f"camera{index}", "file": name,
                                                                       "truth": truth, "condition": condition}, cap)
            log.add(last)
            print(f"{name} truth={truth or '?'} -> {last['decision']} ({last['reason']}) device_ok={last['device_ok']} {last['t_total_ms']}ms")
    finally:
        cam.release(); cv2.destroyAllWindows(); log.close()
        if dev is not None:
            dev.send("HOME")


def fake_model_from_name(seed=0):
    """No AI: dark pictures look like defects. Only for testing the path end to end."""
    def model(image):
        m = float(np.asarray(image).mean())
        return [{"label": "dark_spot", "score": round(max(0.0, (128 - m) / 128), 4), "box": [0, 0, 10, 10]}] if m < 128 else []
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["folder", "camera"])
    ap.add_argument("source")
    ap.add_argument("--model", choices=["fake", "owl"], default="fake")
    ap.add_argument("--prompts"); ap.add_argument("--script"); ap.add_argument("--category")
    ap.add_argument("--official", default=None)
    ap.add_argument("--reject", type=float, default=0.30); ap.add_argument("--review", type=float, default=0.10)
    ap.add_argument("--device", default="sim", help="sim | none | COM3 ...")
    ap.add_argument("--log", default=None); ap.add_argument("--condition", default="")
    a = ap.parse_args()
    if a.model == "owl":
        from .owl_model import OwlFilterModel
        model = OwlFilterModel(a.prompts, a.script, a.category, a.official)
    else:
        model = fake_model_from_name()
    log = a.log or f"logs/{a.mode}_{datetime.now():%m%d_%H%M%S}.csv"
    pol = Policy(a.reject, a.review)
    if a.mode == "folder":
        rows = run_folder(a.source, model, pol, a.device, log)
        print(f"{len(rows)} pictures -> {log}")
    else:
        run_camera(int(a.source), model, pol, a.device, log, a.condition)


if __name__ == "__main__":
    main()
