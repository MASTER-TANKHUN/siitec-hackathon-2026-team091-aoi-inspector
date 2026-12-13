"""ภาพสไลด์ Nightmare: รัน entry แบบเต็ม (my_preprocess -> OWLv2 -> my_filter -> my_control) บนไฟล์ภาพด่านโหดที่มีอยู่แล้ว
แล้ววาดผลด้วย my_draw เก็บเฉพาะภาพที่ตอบถูก. ใช้เลือกรูปเท่านั้น ไม่ใช่ตัวเลขคะแนน (เลือกเฉพาะการ์ดเสีย).
ภาพ: neon/scratch/owl_cache/imgs (harsh_suite, white_light_mono, real_spot, white_glare_shadow) + round2_gemini/scratch/cache prac_harsh
รันจาก slides_draft/: python -u -X utf8 tools/nm_live_pick.py data/v8_snap_2156 [cpu|xpu]
--plain = เฉพาะ prac_harsh 8 ด่านไม่ใช่สี ทุกการ์ด (160 ภาพ) + พิมพ์ผลรายด่าน, เก็บที่ data/nm_plain"""
import sys, json, time
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
ROOT = Path("D:/siit hack/final_kit_2")
sys.path.insert(0, str(ROOT / "round2_work"))
import numpy as np, cv2
import common, run_app
PLAIN = "--plain" in sys.argv
FEW = "--colour-few" in sys.argv   # ภาพไว้วาดสไลด์เท่านั้น: harsh_suite การ์ด 01 07 17 ด่านละ 3 ภาพ (ไม่ใช่คะแนน)
sys.argv = [a for a in sys.argv if a not in ("--plain", "--colour-few")]
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device=dev)
prompts, ns = run_app.load_entry(sys.argv[1])
ns["print"] = lambda *a, **k: None
app = run_app.app
OUT = ROOT / ("slides_draft/data/nm_plain" if PLAIN else "slides_draft/data/nm_colour_few" if FEW else "slides_draft/data/nm_live"); OUT.mkdir(parents=True, exist_ok=True)


def run(v):
    for k, val in (("history", []), ("_last_good", None), ("_bad_streak", 0), ("_prev_thumb", None)):
        if k in ns: ns[k] = val
    seen, offset = v, None
    if "my_preprocess" in ns:
        o = ns["my_preprocess"](v.copy())
        if isinstance(o, tuple): seen, offset = o[0], (o[1], o[2])
        else: seen = o
        if seen.ndim == 2: seen = np.dstack([seen] * 3)
    dets = common.owl().find(seen, prompts, prompts.negatives, threshold=app.DETECT_MIN)[:app.MAX_DETECTIONS]
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        if offset is not None: d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
        elif seen.shape[:2] != v.shape[:2]:
            sx, sy = v.shape[1] / seen.shape[1], v.shape[0] / seen.shape[0]
            d["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    found = ns["my_filter"](v, [dict(d, box=list(d["box"])) for d in dets])
    cmds = ns["my_control"](found, {})
    return found, run_app.verdict([cmds] if isinstance(cmds, str) else list(cmds or []))


items = []
NC = ROOT / "neon/scratch/owl_cache"
for x in json.load(open(NC / "index.json", encoding="utf8"))["splits"]:
    if FEW and x["split"] == "harsh_suite" and x["key"] in ("01", "07", "17"):
        items.append((f'n_{x["split"]}_{x["id"]:05d}', x["split"], x.get("colour") or x["split"], x["key"], x["truth"], NC / "imgs" / x["img"]))
    if not PLAIN and not FEW and x["split"] in ("harsh_suite", "white_light_mono", "real_spot", "white_glare_shadow") and x["truth"] != "ok":
        items.append((f'n_{x["split"]}_{x["id"]:05d}', x["split"], x.get("colour") or x["split"], x["key"], x["truth"], NC / "imgs" / x["img"]))
GC = ROOT / "round2_gemini/scratch/cache"
for x in json.load(open(GC / "index.json", encoding="utf8")):
    if not FEW and x["split"] == "prac_harsh" and (PLAIN or x["truth"] != "ok"):
        items.append((f'g_{x["hazard"]}_{x["idx"]:05d}', "prac_harsh", x["hazard"], x["key"], x["truth"], GC / x["img_path"]))
print(len(items), "images on", dev, flush=True)

rows, t0 = [], time.time()
for n, (tag, group, hz, key, truth, path) in enumerate(items):
    v = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    found, got = run(v)
    ok = got == truth
    rows.append({"tag": tag, "group": group, "hz": hz, "key": key, "truth": truth, "got": got, "ok": ok,
                 "match": float(found[0].get("match", 0)) if found else 0.0, "bright": float(v.mean())})
    if ok:
        try:
            dr = ns["my_draw"](v, found, {})
        except TypeError:
            dr = ns["my_draw"](v, found)
        cv2.imwrite(str(OUT / f"{tag}.jpg"), cv2.cvtColor(dr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if n % 40 == 0: print(n, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(OUT / "rows.json", "w", encoding="utf8"), ensure_ascii=False, indent=0)
import collections
hz = collections.defaultdict(lambda: [0, 0])
for r in rows: hz[r["hz"]][0] += r["ok"]; hz[r["hz"]][1] += 1
print(sys.argv[1], dev, "total", sum(r["ok"] for r in rows), "/", len(rows),
      "| NG->OK", sum(r["truth"] != "ok" and r["got"] == "ok" for r in rows),
      "| OK->NG", sum(r["truth"] == "ok" and r["got"] != "ok" for r in rows), flush=True)
print("per hazard:", {k: f"{a}/{b}" for k, (a, b) in hz.items()}, flush=True)
for r in rows:
    if not r["ok"]: print("  wrong", r["tag"], r["key"], r["truth"], "->", r["got"], flush=True)
print("done", len(rows), f"{time.time() - t0:.0f}s", flush=True)
