"""Card photo recorder (no AI). Webcam in the browser -> press a button -> JPEG saved here, then the next card.
Run:  python -X utf8 server.py      then open  http://localhost:8770  in Chrome.
Photos go to  final_kit_2/real_photos/rig_<date>_<time>_<condition>/shot_001.jpg, shot_002.jpg ... (any order; Claude labels them later)."""
import json, re, time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
PICS = KIT / "round2_official" / "pictures"          # the organizer's 20 pictures (read only, shown as a reference)
OUT = KIT / "real_photos"
PORT = 8770
CARDS = sorted(p.stem for p in PICS.glob("[0-9][0-9]_*.jpg"))   # ['01_NG', '02_OK', ...]


def safe(s):
    return re.sub(r'[\\/:*?"<>|\s]+', "_", s).strip("_")[:40] or "x"


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/cards":
            return self._send(200, json.dumps(CARDS))
        if u.path.startswith("/ref/"):
            name = safe(unquote(u.path[5:]))
            f = PICS / f"{name}.jpg"
            if name in CARDS and f.exists():
                return self._send(200, f.read_bytes(), "image/jpeg")
        return self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/save":
            return self._send(404, "not found", "text/plain")
        q = parse_qs(u.query)
        session = safe(q.get("session", [""])[0])
        if not session.startswith("rig_"):
            return self._send(400, json.dumps({"error": "bad session"}))
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not data.startswith(b"\xff\xd8"):
            return self._send(400, json.dumps({"error": "not a jpeg"}))
        d = OUT / session; d.mkdir(parents=True, exist_ok=True)
        k = 1
        while (d / f"shot_{k:03d}.jpg").exists():
            k += 1
        (d / f"shot_{k:03d}.jpg").write_bytes(data)
        print(time.strftime("%H:%M:%S"), "saved", d.name, f"shot_{k:03d}.jpg", len(data) // 1024, "KB", flush=True)
        return self._send(200, json.dumps({"file": f"{d.name}/shot_{k:03d}.jpg", "k": k}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"{len(CARDS)} cards · open http://localhost:{PORT} · photos -> {OUT}", flush=True)
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
