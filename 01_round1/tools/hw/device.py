"""Talk to the sorter board. One request at a time, no threads: write a frame, read lines until the matching
ACK/NAK or timeout, retry with the SAME seq (the board re-acks a repeated seq without moving again).

  Device(SerialLink("COM3"))   real board (pyserial)
  Device(SimLink())            in-process board with the same rules as the firmware (tests, demo without hardware)
"""
import time
from dataclasses import dataclass, field

from . import protocol as P


@dataclass
class Result:
    ok: bool
    cmd: str
    reply: "P.Reply | None" = None
    attempts: int = 0
    latency_ms: float = 0.0
    error: str = ""
    events: list = field(default_factory=list)


class Device:
    def __init__(self, link, timeout=0.8, retries=3):
        self.link, self.timeout, self.retries = link, timeout, retries
        self.seq = 0

    def send(self, cmd, arg=None) -> Result:
        seq = self.seq
        self.seq = (self.seq + 1) % 256
        frame = P.encode(seq, cmd, arg)                  # raises before touching the wire if invalid
        t0, events, last = time.perf_counter(), [], "timeout"
        for attempt in range(1, self.retries + 1):
            self.link.write(frame)
            deadline = time.perf_counter() + self.timeout
            while time.perf_counter() < deadline:
                line = self.link.readline(max(0.0, deadline - time.perf_counter()))
                if not line:
                    continue
                try:
                    r = P.parse_reply(line)
                except P.ProtocolError:
                    last = "garbled reply"
                    continue
                if r.kind in ("READY", "EVT"):
                    events.append(f"{r.kind}:{r.info}")
                    continue
                if r.seq != seq:
                    continue                             # late reply of an older request
                if r.kind == "ACK":
                    return Result(True, cmd, r, attempt, (time.perf_counter() - t0) * 1000, "", events)
                last = f"NAK {r.info}"
                if r.info in ("BADCMD", "BADARG"):         # retry cannot help
                    return Result(False, cmd, r, attempt, (time.perf_counter() - t0) * 1000, last, events)
                if r.info == "BUSY":
                    time.sleep(min(0.05, self.timeout / 4))
                break                                    # BADCS / BUSY / OVERFLOW: resend same seq
            else:
                last = "timeout"
        return Result(False, cmd, None, self.retries, (time.perf_counter() - t0) * 1000, last, events)


class SerialLink:
    def __init__(self, port, baud=115200, boot_wait=2.0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(boot_wait)                            # UNO resets when the port opens
        self.ser.reset_input_buffer()

    def write(self, frame):
        self.ser.write(frame.encode("ascii"))
        self.ser.flush()

    def readline(self, timeout):
        self.ser.timeout = max(0.001, timeout)
        return self.ser.readline().decode("ascii", errors="replace")

    def close(self):
        self.ser.close()


# ------------------------------------------------------------------ simulator (mirror of the firmware)
class SimBoard:
    """Same rules as sorter_v2.ino: checksum, duplicate seq, busy while a sort move runs, comm watchdog."""
    HOME_ANGLE, PASS_ANGLE, REJECT_ANGLE, REVIEW_ANGLE = 90, 90, 150, 30
    HOLD_MS, WATCHDOG_MS = 600, 5000

    def __init__(self):
        self.now = 0
        self.angle = self.HOME_ANGLE
        self.busy_until = 0
        self.last_seq, self.last_reply = None, None
        self.last_rx = 0
        self.actuations, self.events = [], []

    def advance(self, ms):
        self.now += ms
        if self.busy_until and self.now >= self.busy_until:
            self.angle, self.busy_until = self.HOME_ANGLE, 0
        if self.now - self.last_rx > self.WATCHDOG_MS and self.angle != self.HOME_ANGLE:
            self.angle = self.HOME_ANGLE
            self.events.append("WATCHDOG")
            return [P.encode_event("EVT", "WATCHDOG")]
        return []

    def handle(self, line, force_busy=False):
        s = line.strip()
        if len(s) > P.MAX_LINE:
            return P.encode_reply("NAK", 0, "OVERFLOW")
        if "*" not in s:
            return P.encode_reply("NAK", 0, "BADCS")
        body, cs = s.rsplit("*", 1)
        parts = body.split(":")
        seq = int(parts[0]) if parts[0].isdigit() and int(parts[0]) <= 255 else 0
        if P.checksum(body) != cs.upper():
            return P.encode_reply("NAK", seq, "BADCS")
        self.last_rx = self.now
        if seq == self.last_seq and self.last_reply:
            return self.last_reply                     # retry: same answer, no second move
        cmd = parts[1] if len(parts) > 1 else ""
        if cmd not in P.COMMANDS:
            return P.encode_reply("NAK", seq, "BADCMD")
        if cmd in P.ACTUATE and (force_busy or self.busy_until):
            return P.encode_reply("NAK", seq, "BUSY")  # BUSY is not remembered: the retry runs
        if cmd == "PING":
            info = "PONG"
        elif cmd == "STATUS":
            info = f"STATUS:{'BUSY' if self.busy_until else 'IDLE'}:{self.angle}"
        elif cmd == "ANGLE":
            if len(parts) != 3 or not parts[2].isdigit() or int(parts[2]) > 180:
                return P.encode_reply("NAK", seq, "BADARG")
            self.angle = int(parts[2]); info = f"ANGLE:{self.angle}"
            self.actuations.append(f"ANGLE:{self.angle}")
        elif cmd == "HOME":
            self.angle, self.busy_until = self.HOME_ANGLE, 0; info = "HOME"
            self.actuations.append("HOME")
        else:
            target = {"PASS": self.PASS_ANGLE, "REJECT": self.REJECT_ANGLE, "REVIEW": self.REVIEW_ANGLE}[cmd]
            self.angle, self.busy_until = target, self.now + self.HOLD_MS
            info = cmd
            self.actuations.append(cmd)
        reply = P.encode_reply("ACK", seq, info)
        self.last_seq, self.last_reply = seq, reply
        return reply


class SimLink:
    """Fault injection: drop_replies / corrupt_requests = attempt numbers (0-based); busy_for = how many
    actuation requests get BUSY; dead = never answers; events_before_reply = lines sent before each reply."""

    def __init__(self, drop_replies=(), corrupt_requests=(), busy_for=0, dead=False, events_before_reply=(), ms_per_request=700):
        self.sim = SimBoard()
        self.drop, self.corrupt = set(drop_replies), set(corrupt_requests)
        self.busy_left, self.dead = busy_for, dead
        self.pre = list(events_before_reply)
        self.ms = ms_per_request
        self.n = 0
        self.out = []

    def write(self, frame):
        k = self.n
        self.n += 1
        if self.dead:
            return
        self.out += self.sim.advance(self.ms)          # time passes between sorted parts
        if k in self.corrupt:
            frame = frame.replace(":", ";", 1)
        busy = False
        if self.busy_left and frame.split("*")[0].split(":")[1:2] and frame.split("*")[0].split(":")[1] in P.ACTUATE:
            self.busy_left -= 1
            busy = True
        reply = self.sim.handle(frame, force_busy=busy)
        if k in self.drop:
            return
        self.out += [e if e.endswith("\n") else P.encode_event(*e.split(":", 1)) for e in self.pre]
        self.out.append(reply)

    def readline(self, timeout):
        if self.out:
            return self.out.pop(0)
        time.sleep(min(timeout, 0.005))
        return ""
