"""End to end without hardware: folder of pictures -> fake model -> validator -> simulated board -> CSV -> test table."""
import csv
import json

import numpy as np
from PIL import Image

from hw import pipeline, testtable
from hw.decision import Policy


def make_folder(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    labels = []
    for i, (truth, cond) in enumerate([("PASS", "normal"), ("REJECT", "normal"), ("REJECT", "dark"), ("PASS", "dark")]):
        Image.fromarray(np.full((64, 64, 3), 40 * i, np.uint8)).save(imgs / f"p{i}.jpg")
        labels.append({"file": f"p{i}.jpg", "truth": truth, "condition": cond})
    (imgs / "labels.json").write_text(json.dumps(labels))
    return imgs


def fake_model(scores):
    it = iter(scores)
    def model(image):
        s = next(it)
        return [] if s is None else [{"label": "defect", "score": s, "box": [1, 1, 20, 20]}]
    return model


def test_run_folder_writes_one_row_per_picture(tmp_path):
    imgs = make_folder(tmp_path)
    log = tmp_path / "log.csv"
    rows = pipeline.run_folder(imgs, fake_model([None, 0.9, 0.2, None]), Policy(0.3, 0.1), "sim", log)
    assert len(rows) == 4
    got = list(csv.DictReader(open(log, encoding="utf-8")))
    assert [r["decision"] for r in got] == ["PASS", "REJECT", "REVIEW", "PASS"]
    assert all(r["device_ok"] == "1" for r in got)
    for k in ("t_model_ms", "t_device_ms", "cmd", "ack", "condition", "truth"):
        assert k in got[0]


def test_model_crash_becomes_review_and_pipeline_continues(tmp_path):
    imgs = make_folder(tmp_path)
    def boom(image):
        raise RuntimeError("cuda out of memory")
    rows = pipeline.run_folder(imgs, boom, Policy(0.3, 0.1), "sim", tmp_path / "l.csv")
    assert [r["decision"] for r in rows] == ["REVIEW"] * 4
    assert all("model error" in r["reason"] for r in rows)


def test_test_table_metrics(tmp_path):
    imgs = make_folder(tmp_path)
    log = tmp_path / "log.csv"
    pipeline.run_folder(imgs, fake_model([None, 0.9, 0.05, 0.5]), Policy(0.3, 0.1), "sim", log)
    m = testtable.metrics(testtable.load([log]))
    assert m["n"] == 4
    assert m["escape"] == 1          # REJECT truth decided PASS (the costly error)
    assert m["false_reject"] == 1    # PASS truth decided REJECT
    assert m["device_ok_rate"] == 1.0
    by = testtable.by_condition(testtable.load([log]))
    assert set(by) == {"normal", "dark"}
