"""Validator between the model and the board. Every model output becomes exactly PASS, REJECT or REVIEW.
Anything malformed, unknown or errored becomes REVIEW (a person checks it): it is never let through as PASS."""
import math
from dataclasses import dataclass
from enum import Enum


class Decision(Enum):
    PASS = "PASS"
    REJECT = "REJECT"
    REVIEW = "REVIEW"


@dataclass(frozen=True)
class Policy:
    reject: float = 0.30          # any kept box with score >= reject -> REJECT
    review: float = 0.10          # any kept box with review <= score < reject -> REVIEW

    def __post_init__(self):
        if not (0.0 <= self.review <= self.reject <= 1.0):
            raise ValueError("need 0 <= review <= reject <= 1")


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str
    top_label: str = ""
    top_score: float = float("nan")
    n_boxes: int = 0


def _valid_box(d):
    if not isinstance(d, dict):
        return False
    s, b = d.get("score"), d.get("box")
    if not isinstance(d.get("label"), str) or isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s):
        return False
    return isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)


def decide_boxes(dets, policy: Policy) -> Verdict:
    """dets = my_filter output: [{"label", "score", "box"}]."""
    if not isinstance(dets, (list, tuple)):
        return Verdict(Decision.REVIEW, f"malformed: not a list ({type(dets).__name__})")
    if not all(_valid_box(d) for d in dets):
        return Verdict(Decision.REVIEW, "malformed: bad box entry", n_boxes=len(dets))
    if not dets:
        return Verdict(Decision.PASS, "no box kept")
    top = max(dets, key=lambda d: d["score"])
    s = float(top["score"])
    kw = dict(top_label=top["label"], top_score=s, n_boxes=len(dets))
    if s >= policy.reject:
        return Verdict(Decision.REJECT, f"{top['label']} {s:.3f} >= {policy.reject}", **kw)
    if s >= policy.review:
        return Verdict(Decision.REVIEW, f"{top['label']} {s:.3f} in [{policy.review}, {policy.reject})", **kw)
    return Verdict(Decision.PASS, f"top {s:.3f} < {policy.review}", **kw)


def decide_text(text) -> Verdict:
    """For a text-answering model (VLM): only the exact word PASS / REJECT / REVIEW counts."""
    if isinstance(text, str):
        t = text.strip().upper()
        if t in Decision.__members__:
            return Verdict(Decision[t], f"text {t}")
    return Verdict(Decision.REVIEW, f"malformed: text {str(text)[:40]!r}")


def to_command(decision: Decision) -> str:
    return decision.value
