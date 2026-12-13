"""ภาพสไลด์ Nightmare: สร้างภาพหลายแบบต่อด่าน รัน entry (OWLv2 + my_filter) แล้ววาดผลด้วย my_draw
เก็บเฉพาะภาพ + ผลรายภาพไว้เลือกภาพ ไม่ใช่ตัวเลขคะแนน (ตัวเลขรันครั้งเดียวตอนท้าย).
รันจาก round2_work/: python -u -X utf8 gpulock.py claude -- python -u -X utf8 ../slides_draft/tools/nm_pick.py ../ENTRY
ชุดสี = neon/tools/fx_harsh.py harsh_suite (seed 7 กับ 101) · ชุดไม่ใช่สี = round2_gemini/scratch/harsh_aug.py (seed 42 กับ 43)"""
import sys, json
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
ROOT = Path("D:/siit hack/final_kit_2")
sys.path.insert(0, str(ROOT / "round2_work")); sys.path.insert(0, str(ROOT / "neon/tools")); sys.path.insert(0, str(ROOT / "round2_gemini/scratch"))
import numpy as np, cv2, torch
import fx_harsh, harsh_aug, common, run_app
dev = "xpu" if getattr(torch, "xpu", None) and torch.xpu.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device=dev)
entry = sys.argv[1]
prompts, ns = run_app.load_entry(entry)
ns["print"] = lambda *a, **k: None
app = run_app.app
OUT = ROOT / "slides_draft/data/nm_pick"; OUT.mkdir(parents=True, exist_ok=True)
pics = list(common.practice())


def run(v):
    ns["history"] = []
    if "_last_good" in ns: ns["_last_good"] = None
    seen, offset = v, None
    if "my_preprocess" in ns:
        o = ns["my_preprocess"](v.copy())
        if isinstance(o, tuple): seen, offset = o[0], (o[1], o[2])
        else: seen = o
    dets = common.owl().find(seen, prompts, prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
    for d in dets:
        if offset is not None:
            x1, y1, x2, y2 = d["box"]; d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
    found = ns["my_filter"](v, [dict(d, box=list(d["box"])) for d in dets])
    cmds = ns["my_control"](found, {})
    got = run_app.verdict([cmds] if isinstance(cmds, str) else list(cmds or []))
    return found, got


rows = []
def save(tag, key, v, found, got):
    truth = common.TRUTH[key]
    cv2.imwrite(str(OUT / f"{tag}_raw.jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    dr = ns["my_draw"](v, found, {}) if found else v
    cv2.imwrite(str(OUT / f"{tag}_draw.jpg"), cv2.cvtColor(dr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    rows.append({"tag": tag, "key": key, "truth": truth, "got": got, "match": float(found[0]["match"]) if found else 0.0})

# ชุดสี 7 ด่าน (ลำดับเดียวกับ harsh_check: ต่อการ์ด 7 ภาพ ภาพที่ i = ด่าน i)
for seed in (7, 101):
    aug = fx_harsh.make("contest+harsh_suite"); rng = np.random.default_rng(seed)
    for key, img in pics:
        for i in range(7):
            v = aug.contest_view(img, rng, 1.0)
            found, got = run(v)
            save(f"c{i}_{key}_s{seed}", key, v, found, got)
    print("colour seed", seed, "done", flush=True)

# ชุดไม่ใช่สี 8 ด่าน
for seed in (42, 43):
    rng = np.random.default_rng(seed)
    for key, img in pics:
        for j, hz in enumerate(harsh_aug.HAZARDS):
            v = harsh_aug.harsh_view(img, rng, hz)
            found, got = run(v)
            save(f"h{j}_{key}_s{seed}", key, v, found, got)
    print("plain seed", seed, "done", flush=True)

json.dump(rows, open(OUT / "rows.json", "w", encoding="utf8"), ensure_ascii=False, indent=0)
print("saved", len(rows), "images to", OUT, flush=True)
