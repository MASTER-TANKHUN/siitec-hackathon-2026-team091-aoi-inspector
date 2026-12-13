"""แอปถ่ายครั้งเดียว: เหมือนแอปผู้จัดโหมดถ่ายภาพ แต่ภาพใหญ่ กดครั้งเดียวได้คำตอบ
ลำดับเดียวกับแอปผู้จัด: my_preprocess -> OWLv2 (DETECT_MIN, MAX_DETECTIONS) -> my_filter -> my_control -> my_draw
เลือกตัวล่าสุดเอง (v7 astra > v6c > v6 neon > v5b > v5) และโหลดสคริปต์ใหม่เมื่อไฟล์เปลี่ยน
รัน (จาก final_kit_2/):  python -X utf8 snap_app/server.py            -> http://127.0.0.1:8790
OWLv2 ใช้ CPU (~3 วิ/ภาพ) เพื่อไม่แย่ง GPU กับงานอื่น · Arduino ปิดไว้ก่อน เปิดได้ในหน้าเว็บ"""
import sys, os, json, time, glob, base64, hashlib, threading, inspect
from pathlib import Path
from unittest import mock
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

KIT = Path(__file__).resolve().parent.parent
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules.setdefault(m, mock.MagicMock())
sys.path.insert(0, str(KIT / "round2_work"))
import numpy as np, cv2
import common                                   # adds round2_official to sys.path (read only)
import siitec_app as app

PORT = 8790
HERE = Path(__file__).resolve().parent


def candidates():
    """[(name, folder)] newest version first; only folders with script.py + prompts.txt."""
    out = []
    for f in sorted(glob.glob(str(KIT / "neon" / "candidates" / "v8*")), reverse=True):
        out.append((f"v8 neon · {Path(f).name}", Path(f)))
    for f in sorted(glob.glob(str(KIT / "astra" / "candidates" / "v7*")), reverse=True):
        out.append((f"v7 astra · {Path(f).name}", Path(f)))
    out += [("v6c (v6 + แก้สลับการ์ด)", KIT / "ENTRY_v6c"),
            ("v6 neon", KIT / "neon" / "candidates" / "v6_neon"),
            ("v5b", KIT / "ENTRY_v5b_both"),
            ("v5 (ตัวส่งตอนนี้)", KIT / "ENTRY")]
    return [(n, p) for n, p in out if (p / "script.py").is_file() and (p / "prompts.txt").is_file()]


class Board:
    """Arduino on a serial port. Not the organizer's _LocalArduino: on this Windows laptop it sets the port timeout
    AFTER writing each command, which reconfigures the port and loses the reply (every command -> TIMEOUT,
    checked 12 Dec 17:30). Here the timeout is set once and never changed."""

    def __init__(self, port=None):
        import serial
        from serial.tools import list_ports
        if not port:
            found = [p.device for p in list_ports.comports() if p.vid in common.sio.KNOWN_USB]
            if not found:
                raise RuntimeError("ไม่เจอ Arduino (ตรวจสาย USB)")
            port = found[0]
        self.name = port
        self._s = serial.Serial(port, common.sio.BAUD, timeout=3.0)
        self.boot = self._s.readline().decode(errors="replace").strip()   # the Uno restarts on open, then READY
        self.lock = threading.Lock()

    def send(self, cmd):
        with self.lock:
            try:
                self._s.reset_input_buffer()
                self._s.write((cmd.strip() + "\n").encode())
                r = self._s.readline().decode(errors="replace").strip()
                return r or "TIMEOUT"
            except Exception as e:
                return f"ERR {e}"

    def read(self, k):
        return app._parse_read(k, self.send("READ " + k))

    def close(self):
        try:
            self._s.close()
        except Exception:
            pass


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.owl = None
        self.choice = None            # folder name picked in the page; None = newest
        self.key = None               # (folder, md5 script, md5 prompts) of what is loaded
        self.name, self.prompts, self.fns, self.md5 = "", None, {}, ""
        self.board, self.board_err = None, ""

    def _pick(self):
        c = candidates()
        if self.choice:
            for n, p in c:
                if str(p) == self.choice:
                    return n, p
        return c[0]

    def _load(self):
        name, folder = self._pick()
        s, pr = (folder / "script.py").read_bytes(), (folder / "prompts.txt").read_bytes()
        key = (str(folder), hashlib.md5(s).hexdigest(), hashlib.md5(pr).hexdigest())
        if key == self.key:
            return
        prompts, perr = app.parse_prompts(pr.decode("utf-8"))
        if perr:
            raise RuntimeError(f"prompts.txt: {perr}")
        ns = {"np": np, "cv2": cv2, "time": time, "print": lambda *a, **k: None, "__name__": "script"}
        exec(compile(s.decode("utf-8"), str(folder / "script.py"), "exec"), ns)
        self.name, self.prompts, self.md5, self.key = name, prompts, key[1][:8], key
        self.fns = {k: ns[k] for k in ("my_preprocess", "my_filter", "my_control", "my_draw") if callable(ns.get(k))}

    def state(self):
        with self.lock:
            try:
                self._load()
                err = ""
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            return {"versions": [{"name": n, "path": str(p)} for n, p in candidates()],
                    "current": self.key[0] if self.key else "", "name": self.name, "md5": self.md5,
                    "auto": self.choice is None, "arduino": self.board.name if self.board else "",
                    "arduino_err": self.board_err, "err": err, "owl_ready": self.owl is not None}

    def set_arduino(self, on, port=None):
        with self.lock:
            if self.board:
                self.board.close()
                self.board = None
            self.board_err = ""
            if on:
                try:
                    self.board = Board(port or None)
                except Exception as e:
                    self.board_err = f"{type(e).__name__}: {e}"

    def snap(self, img):
        with self.lock:
            t0 = time.time()
            self._load()
            if self.owl is None:
                self.owl = common.sio.load_owl("cpu")
            fns, errors = self.fns, {}
            seen, offset = img, None
            if "my_preprocess" in fns:
                try:
                    out = fns["my_preprocess"](img.copy())
                    if isinstance(out, tuple) and len(out) == 3:
                        offset, out = (float(out[1]), float(out[2])), out[0]
                    pic, e = app._as_picture(out)
                    if e:
                        errors["my_preprocess"] = e
                    else:
                        seen = pic
                except Exception as e:
                    errors["my_preprocess"] = f"{type(e).__name__}: {e}"
                    offset = None
            t1 = time.time()
            dets = self.owl.find(seen, self.prompts, self.prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
            t_owl = time.time() - t1
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                if offset is not None:
                    d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
                elif seen.shape[:2] != img.shape[:2]:
                    sx, sy = img.shape[1] / seen.shape[1], img.shape[0] / seen.shape[0]
                    d["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            found = [d for d in dets if d["score"] >= 0.2]
            t2 = time.time()
            if "my_filter" in fns:
                try:
                    found = list(fns["my_filter"](img, [dict(d, box=list(d["box"])) for d in dets]))
                except Exception as e:
                    errors["my_filter"] = f"{type(e).__name__}: {e}"
            t_filter = time.time() - t2
            cmds = []
            if "my_control" in fns:
                try:
                    read = self.board.read if self.board else (lambda k: None)
                    out = fns["my_control"](found, app.Sensors(read)) or []
                    cmds = [out] if isinstance(out, str) else [c.strip() for c in out if str(c).strip()]
                except Exception as e:
                    errors["my_control"] = f"{type(e).__name__}: {e}"
            # the picture the AI saw (a crop is shown in place, the rest dimmed), like the official snapshot
            if offset is not None:
                canvas = (img * 0.35).astype(np.uint8)
                ox, oy = int(offset[0]), int(offset[1])
                h, w = min(seen.shape[0], img.shape[0] - oy), min(seen.shape[1], img.shape[1] - ox)
                if h > 0 and w > 0:
                    canvas[oy:oy + h, ox:ox + w] = seen[:h, :w]
                seen = canvas
            if seen.shape[:2] != img.shape[:2]:
                seen = cv2.resize(seen, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
            drawn = None
            if "my_draw" in fns:
                try:
                    fn = fns["my_draw"]
                    args = [seen.copy(), [dict(d, box=list(d["box"])) for d in found]]
                    try:
                        if len(inspect.signature(fn).parameters) >= 3:
                            args.append([])
                    except (TypeError, ValueError):
                        pass
                    a = np.asarray(fn(*args))
                    if a.ndim == 3 and a.shape[:2] == img.shape[:2]:
                        drawn = np.clip(a, 0, 255).astype(np.uint8)
                except Exception as e:
                    errors["my_draw"] = f"{type(e).__name__}: {e}"
            if drawn is None:
                drawn = app.default_draw(seen, found)
            sent = []
            if self.board:
                for c in cmds:
                    sent.append([c, str(self.board.send(c))])
            f0 = found[0] if found else {}
            info = {k: f0[k] for k in ("type", "result", "match", "why", "miss_parts", "label", "score")
                    if k in f0 and isinstance(f0[k], (str, int, float, list))}
            jpg = base64.b64encode(app._jpeg(drawn, 88)).decode()
            return {"cmds": cmds, "sent": sent, "info": info, "n_dets": len(dets), "n_found": len(found),
                    "errors": errors, "image": jpg, "name": self.name, "md5": self.md5,
                    "ms": {"owl": round(t_owl * 1000), "filter": round(t_filter * 1000),
                           "total": round((time.time() - t0) * 1000)}}


E = Engine()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self._send(200, E.state())
        self._send(404, {"err": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 20_000_000:
            return self._send(400, {"err": "bad length"})
        body = self.rfile.read(n)
        try:
            if self.path == "/api/snap":
                if body[:2] != b"\xff\xd8":
                    return self._send(400, {"err": "ต้องเป็น JPEG"})
                bgr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    return self._send(400, {"err": "อ่านภาพไม่ได้"})
                return self._send(200, E.snap(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            data = json.loads(body.decode("utf-8"))
            if self.path == "/api/version":
                p = data.get("path") or None
                if p and p not in [str(q) for _, q in candidates()]:
                    return self._send(400, {"err": "ไม่รู้จักตัวนี้"})
                E.choice = p
                return self._send(200, E.state())
            if self.path == "/api/arduino":
                E.set_arduino(bool(data.get("on")), data.get("port"))
                return self._send(200, E.state())
        except Exception as e:
            return self._send(500, {"err": f"{type(e).__name__}: {e}"})
        self._send(404, {"err": "not found"})


if __name__ == "__main__":
    print("กำลังโหลด OWLv2 บน CPU ...", flush=True)
    E.owl = common.sio.load_owl("cpu")
    print(E.state()["name"], "พร้อม", flush=True)
    print(f"เปิด http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
