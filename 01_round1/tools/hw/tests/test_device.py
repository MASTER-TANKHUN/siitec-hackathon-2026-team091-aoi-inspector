"""Device link with the in-process simulator (same rules as firmware/sorter_v2.ino)."""
from hw.device import Device, SimLink


def test_ping_and_actuate():
    dev = Device(SimLink())
    assert dev.send("PING").ok
    r = dev.send("REJECT")
    assert r.ok and r.reply.info.startswith("REJECT")
    assert dev.link.sim.actuations == ["REJECT"]


def test_lost_ack_is_retried_without_moving_twice():
    sim_link = SimLink(drop_replies=[0])           # first reply lost
    dev = Device(sim_link, timeout=0.05, retries=3)
    r = dev.send("REJECT")
    assert r.ok and r.attempts == 2
    assert sim_link.sim.actuations == ["REJECT"]    # duplicate seq re-acked, not re-run


def test_corrupted_request_gets_nak_then_retry_succeeds():
    link = SimLink(corrupt_requests=[0])
    dev = Device(link, timeout=0.05, retries=3)
    r = dev.send("PASS")
    assert r.ok and r.attempts == 2


def test_busy_board_is_retried():
    link = SimLink(busy_for=1)                      # first actuation command answered BUSY
    dev = Device(link, timeout=0.05, retries=3)
    r = dev.send("REJECT")
    assert r.ok and r.attempts == 2


def test_dead_board_reports_failure_not_exception():
    link = SimLink(dead=True)
    dev = Device(link, timeout=0.02, retries=2)
    r = dev.send("REJECT")
    assert not r.ok and r.error == "timeout" and r.attempts == 2


def test_unsolicited_events_are_skipped():
    link = SimLink(events_before_reply=["EVT:WATCHDOG"])
    dev = Device(link, timeout=0.05)
    assert dev.send("PING").ok


def test_sequence_wraps():
    dev = Device(SimLink())
    for _ in range(300):
        assert dev.send("PING").ok


def test_watchdog_returns_home_after_silence():
    link = SimLink()
    dev = Device(link)
    dev.send("ANGLE", 120)
    link.sim.advance(link.sim.WATCHDOG_MS + 1)
    assert link.sim.angle == link.sim.HOME_ANGLE
    assert "WATCHDOG" in link.sim.events
