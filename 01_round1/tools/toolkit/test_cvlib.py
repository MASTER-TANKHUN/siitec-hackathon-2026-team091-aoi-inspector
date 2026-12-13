"""ตรวจว่า cvlib ให้ผลเท่ากับฟังก์ชันต้นฉบับใน submit_v9 บนภาพจริงของรอบ 1 และวัดเวลา
รัน: python -X utf8 10_finals/toolkit/test_cvlib.py   (หรือ python -m pytest -q 10_finals/toolkit)"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import cvlib  # noqa: E402

V9 = ROOT / "01_submission" / "submit_v9" / "script.py"
DATA = ROOT / "03_data" / "siitec_round1_train"


def _load_v9():
    spec = importlib.util.spec_from_file_location("v9", V9)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _images(per_cat=3):
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    seen = {}
    for r in labels["images"]:
        if seen.get(r["category"], 0) < per_cat:
            seen[r["category"]] = seen.get(r["category"], 0) + 1
            img = cv2.cvtColor(cv2.imread(str(DATA / "images" / r["file"])), cv2.COLOR_BGR2RGB)
            yield r["category"], r["file"], img


def test_same_as_v9():
    v9 = _load_v9()
    for cat, name, img in _images():
        small = cvlib.resize_small(img)
        bright = cat == "bottle"
        m = cvlib.part_mask(small, bright)
        assert np.array_equal(m, v9._part_mask(small, bright)), name
        g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        er = cv2.erode(cvlib.fill_largest(m), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        fr = cvlib.frangi_dark_valley(g, er)
        assert np.allclose(fr, v9._frangi_dark_valley(g, er)), name
        bw = (fr >= 10.0).astype(np.uint8)
        assert cvlib.skeleton_longest(bw) == v9._morph_skel_max(bw), name
        if cat == "bottle":
            info = v9._bottle_info(img)
            ref = v9._bottle_tan_maps(img, info)
            h, w = img.shape[:2]
            t = cvlib.tangential_energy(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32),
                                        (info["cx"] * w, info["cy"] * h), info["rad"] * w)
            assert np.allclose(t["e"], ref["e1"]) and np.allclose(t["g_tan"], ref["g_tan"]), name


def test_boxes():
    assert abs(cvlib.iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-6
    assert cvlib.contain_frac([2, 2, 4, 4], [0, 0, 10, 10]) == 1.0
    dets = [{"label": "a", "score": 0.5, "box": [0, 0, 10, 10]},
            {"label": "a", "score": 0.4, "box": [1, 0, 11, 10]},
            {"label": "b", "score": 0.3, "box": [0, 0, 10, 10]}]
    assert [d["score"] for d in cvlib.nms_same_label(dets)] == [0.5, 0.3]
    tampered = [dict(dets[0], score=0.99)]
    assert cvlib.keep_original(tampered, dets)[0]["score"] == 0.5          # คืนคะแนนเดิมของ OWLv2
    assert cvlib.keep_original([{"label": "a", "score": 1, "box": [0, 0, 9, 9]}], dets) == []  # กรอบที่ไม่มีใน OWLv2 ถูกทิ้ง


def test_maps_run_and_timing():
    for cat, name, img in _images(per_cat=1):
        t0 = time.perf_counter()
        small = cvlib.resize_small(img)
        m = cvlib.part_mask(small, cat == "bottle")
        c = cvlib.part_center(m, prefer_hole=(cat == "metal_nut"))
        maps = [cvlib.rotational_asymmetry(small, m, c)["color"],
                cvlib.angular_anomaly(small, c, c[2])[0],
                cvlib.local_contrast(small, cvlib.fill_largest(m)),
                cvlib.chroma_deviation(small, m)["dch"]]
        for a in maps:
            assert a.shape == small.shape[:2] and np.isfinite(a).all(), name
        print(f"  {cat:10s} {name}: score {cvlib.anomaly_score(maps[0]):6.1f}  {1000 * (time.perf_counter() - t0):.0f} ms")


if __name__ == "__main__":
    for fn in (test_boxes, test_same_as_v9, test_maps_run_and_timing):
        fn()
        print("PASS", fn.__name__)
