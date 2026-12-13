"""One GPU, two AIs (Claude + Gemini): whoever wants the GPU waits in line.

Command line (wraps any command; waits for the lock, runs it, frees the lock even if it crashes):
    python D:/_siit_hack2026/round2_work/gpulock.py <who> -- python evaluate.py entry train 1 0
Python:
    from gpulock import gpu_lock
    with gpu_lock("gemini", "featset train"):
        ...
See who holds it / the queue history:  type D:\\_siit_hack2026\\round2_work\\gpu_queue.log
The OS frees the lock when the holder's process dies, so a crash never leaves it stuck."""
import contextlib, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / ".gpu.lock"
LOG = HERE / "gpu_queue.log"


def _log(msg):
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


@contextlib.contextmanager
def gpu_lock(who, what=""):
    fh = open(LOCK, "a+")
    t0, waited = time.time(), False
    try:
        while True:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not waited:
                    _log(f"WAIT {who}: {what}")
                    print(f"[gpulock] GPU busy, {who} waits in line ...", flush=True)
                    waited = True
                time.sleep(3)
        _log(f"GOT  {who} (waited {time.time() - t0:.0f}s): {what}")
        t1 = time.time()
        yield
    finally:
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_UN)
            _log(f"FREE {who} after {time.time() - t1:.0f}s: {what}")
        except (OSError, UnboundLocalError):
            pass
        fh.close()


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        sys.exit(__doc__)
    who, cmd = sys.argv[1], sys.argv[3:]
    with gpu_lock(who, " ".join(cmd)[:200]):
        sys.exit(subprocess.call(cmd))
