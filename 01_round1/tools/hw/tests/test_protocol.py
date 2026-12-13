"""Protocol: frames, checksum, parsing. Randomised checks use stdlib random (seeded) instead of hypothesis."""
import random
import string

import pytest

from hw import protocol as P


def test_checksum_is_two_hex_xor():
    assert P.checksum("A") == "41"
    assert P.checksum("") == "00"


def test_encode_frame_layout():
    assert P.encode(7, "PASS") == "7:PASS*" + P.checksum("7:PASS") + "\n"
    assert P.encode(12, "ANGLE", 90) == "12:ANGLE:90*" + P.checksum("12:ANGLE:90") + "\n"


@pytest.mark.parametrize("cmd,arg", [("FLY", None), ("ANGLE", None), ("ANGLE", 181), ("ANGLE", -1), ("PASS", 5), ("ANGLE", 9.5)])
def test_encode_rejects_bad_commands(cmd, arg):
    with pytest.raises(P.ProtocolError):
        P.encode(1, cmd, arg)


def test_encode_rejects_bad_seq():
    for seq in (-1, 256, 3.0):
        with pytest.raises(P.ProtocolError):
            P.encode(seq, "PING")


def test_reply_roundtrip_random():
    rng = random.Random(0)
    for _ in range(2000):
        seq = rng.randrange(256)
        kind = rng.choice(["ACK", "NAK"])
        info = rng.choice(["PASS", "REJECT", "BUSY", "BADCS", "ANGLE:45", "STATUS:IDLE:0"])
        line = P.encode_reply(kind, seq, info)
        r = P.parse_reply(line)
        assert (r.kind, r.seq, r.info) == (kind, seq, info)


def test_parse_detects_any_single_char_corruption():
    rng = random.Random(1)
    line = P.encode_reply("ACK", 42, "REJECT").strip()
    body = line[: line.index("*")]
    for _ in range(500):
        i = rng.randrange(len(body))
        c = rng.choice([ch for ch in string.ascii_uppercase + string.digits + ":" if ch != body[i]])
        bad = body[:i] + c + body[i + 1:] + line[line.index("*"):]
        with pytest.raises(P.ProtocolError):
            r = P.parse_reply(bad)
            # a corruption that still checksums cannot exist for one changed char (XOR changes)
            raise AssertionError(f"accepted {bad!r} as {r}")


def test_parse_events_without_seq():
    r = P.parse_reply(P.encode_event("READY", "sorter-v2"))
    assert r.kind == "READY" and r.seq is None and r.info == "sorter-v2"
    r = P.parse_reply(P.encode_event("EVT", "WATCHDOG"))
    assert r.kind == "EVT" and r.info == "WATCHDOG"


@pytest.mark.parametrize("junk", ["", "hello", "ACK:1:PASS", "ACK:1:PASS*ZZ", "ACK:x:PASS*00", "\x00\xff", "ACK:300:PASS*" + P.checksum("ACK:300:PASS")])
def test_parse_rejects_junk(junk):
    with pytest.raises(P.ProtocolError):
        P.parse_reply(junk)


def test_parse_never_raises_other_errors_random_bytes():
    rng = random.Random(2)
    for _ in range(3000):
        s = "".join(chr(rng.randrange(0, 256)) for _ in range(rng.randrange(0, 40)))
        try:
            P.parse_reply(s)
        except P.ProtocolError:
            pass
