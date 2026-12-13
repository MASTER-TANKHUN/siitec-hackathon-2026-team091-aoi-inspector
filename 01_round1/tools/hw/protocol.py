"""Line protocol between the laptop and the sorter board (must match firmware/sorter_v2/sorter_v2.ino).

host  -> board : <seq>:<CMD>[:<arg>]*<CS>\\n          seq 0-255, CS = XOR of all chars before '*', 2 hex digits
board -> host  : ACK:<seq>:<info>*<CS>  |  NAK:<seq>:<reason>*<CS>
board -> host  : READY:<fw>*<CS>  |  EVT:<what>*<CS>   (no seq, unsolicited)

Commands: PING, PASS, REJECT, REVIEW, HOME, STATUS, ANGLE:<0-180>
NAK reasons: BADCS, BADCMD, BADARG, BUSY, OVERFLOW
"""
from dataclasses import dataclass

COMMANDS = {"PING", "PASS", "REJECT", "REVIEW", "HOME", "STATUS", "ANGLE"}
ACTUATE = {"PASS", "REJECT", "REVIEW", "HOME", "ANGLE"}
MAX_LINE = 47                     # firmware buffer is 48 bytes incl. terminator


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class Reply:
    kind: str                     # ACK / NAK / READY / EVT
    seq: "int | None"
    info: str


def checksum(body: str) -> str:
    x = 0
    for ch in body:
        x ^= ord(ch) & 0xFF
    return f"{x:02X}"


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def encode(seq, cmd, arg=None) -> str:
    """One request line. Raises ProtocolError for anything the board would refuse."""
    if not _is_int(seq) or not 0 <= seq <= 255:
        raise ProtocolError(f"bad seq {seq!r}")
    if cmd not in COMMANDS:
        raise ProtocolError(f"bad command {cmd!r}")
    if cmd == "ANGLE":
        if not _is_int(arg) or not 0 <= arg <= 180:
            raise ProtocolError(f"bad angle {arg!r}")
        body = f"{seq}:ANGLE:{arg}"
    else:
        if arg is not None:
            raise ProtocolError(f"{cmd} takes no argument")
        body = f"{seq}:{cmd}"
    line = f"{body}*{checksum(body)}"
    if len(line) > MAX_LINE:
        raise ProtocolError("line too long")
    return line + "\n"


def encode_reply(kind, seq, info) -> str:
    body = f"{kind}:{seq}:{info}"
    return f"{body}*{checksum(body)}\n"


def encode_event(kind, info) -> str:
    body = f"{kind}:{info}"
    return f"{body}*{checksum(body)}\n"


def parse_reply(line) -> Reply:
    """Strict: checksum, known kind, numeric seq in range. Anything else raises ProtocolError."""
    if not isinstance(line, str):
        raise ProtocolError("not text")
    s = line.strip()
    if "*" not in s or not s.isascii():
        raise ProtocolError("no checksum")
    body, cs = s.rsplit("*", 1)
    if len(cs) != 2 or checksum(body) != cs.upper():
        raise ProtocolError("bad checksum")
    parts = body.split(":")
    kind = parts[0]
    if kind in ("READY", "EVT"):
        if len(parts) < 2 or not parts[1]:
            raise ProtocolError("empty event")
        return Reply(kind, None, ":".join(parts[1:]))
    if kind not in ("ACK", "NAK") or len(parts) < 3:
        raise ProtocolError(f"bad reply {s!r}")
    if not parts[1].isdigit() or not 0 <= int(parts[1]) <= 255:
        raise ProtocolError("bad seq")
    info = ":".join(parts[2:])
    if not info:
        raise ProtocolError("empty info")
    return Reply(kind, int(parts[1]), info)
