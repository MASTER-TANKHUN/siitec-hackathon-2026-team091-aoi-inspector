"""Validator: any model output -> exactly one of PASS / REJECT / REVIEW; malformed never becomes PASS."""
import random

import pytest

from hw.decision import Decision, Policy, decide_boxes, decide_text, to_command

POL = Policy(reject=0.30, review=0.10)


def box(label="scratch", score=0.5, b=(10, 10, 50, 50)):
    return {"label": label, "score": score, "box": list(b)}


def test_no_boxes_is_pass():
    d = decide_boxes([], POL)
    assert d.decision is Decision.PASS


def test_strong_box_is_reject():
    assert decide_boxes([box(score=0.31)], POL).decision is Decision.REJECT


def test_middle_box_is_review():
    assert decide_boxes([box(score=0.2)], POL).decision is Decision.REVIEW


def test_weak_box_is_pass():
    assert decide_boxes([box(score=0.05)], POL).decision is Decision.PASS


@pytest.mark.parametrize("bad", [None, "boxes", 3, [None], [{"label": "x"}], [{"score": "high", "label": "x", "box": [0, 0, 1, 1]}],
                                 [{"score": float("nan"), "label": "x", "box": [0, 0, 1, 1]}], [{"score": 0.9, "label": "x", "box": [0, 0, 1]}]])
def test_malformed_model_output_is_review(bad):
    d = decide_boxes(bad, POL)
    assert d.decision is Decision.REVIEW
    assert d.reason.startswith("malformed")


def test_text_exact_tokens_only():
    assert decide_text("PASS").decision is Decision.PASS
    assert decide_text(" reject \n").decision is Decision.REJECT
    assert decide_text("REVIEW").decision is Decision.REVIEW


@pytest.mark.parametrize("txt", ["I think it should PASS", "PASS REJECT", "", None, "ผ่าน", "PASSED", "pass."])
def test_text_anything_else_is_review(txt):
    assert decide_text(txt).decision is Decision.REVIEW


def test_random_inputs_never_crash_and_stay_in_three_states():
    rng = random.Random(0)
    pool = [None, 1, "x", [], {}, float("inf"), -1, [1, 2], {"label": None}]
    for _ in range(3000):
        n = rng.randrange(0, 5)
        dets = []
        for _ in range(n):
            if rng.random() < 0.3:
                dets.append(rng.choice(pool))
            else:
                dets.append(box(score=rng.uniform(-0.2, 1.2)))
        d = decide_boxes(dets, POL)
        assert d.decision in (Decision.PASS, Decision.REJECT, Decision.REVIEW)
        if any(not isinstance(x, dict) for x in dets):
            assert d.decision is not Decision.PASS


def test_commands_map_one_to_one():
    assert to_command(Decision.PASS) == "PASS"
    assert to_command(Decision.REJECT) == "REJECT"
    assert to_command(Decision.REVIEW) == "REVIEW"


def test_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        Policy(reject=0.1, review=0.3)
