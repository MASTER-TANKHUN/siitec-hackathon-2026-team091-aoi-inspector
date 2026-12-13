"""ภาพสไลด์ Nightmare จากแคช OWLv2 ที่มีอยู่แล้ว (ไม่ใช้ GPU): รัน v5 my_filter บนกรอบที่แคชไว้ แล้ววาดด้วย my_draw
- neon/scratch/owl_cache (กรอบ dets_v5 = OWLv2 บนภาพหลัง my_preprocess ของ v5): harsh_suite, white_light_mono, real_spot, white_glare_shadow
- round2_gemini/scratch/cache prac_harsh (กรอบจากภาพดิบ): ใช้เฉพาะภาพที่ light_fix ของ v5 ไม่ทำงาน (ภาพเดียวกับที่ OWLv2 เห็น)
ใช้เลือกรูปเท่านั้น ไม่ใช่ตัวเลขคะแนน. รันจาก slides_draft/: python -X utf8 tools/nm_cache_pick.py ../ENTRY"""
import sys, json
from pathlib import Path
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
ROOT = Path("D:/siit hack/final_kit_2")
sys.path.insert(0, str(ROOT / "round2_work"))
import numpy as np, cv2
import run_app
prompts, ns = run_app.load_entry(sys.argv[1])
ns["print"] = lambda *a, **k: None
OUT = ROOT / "slides_draft/data/nm_cache"; OUT.mkdir(parents=True, exist_ok=True)


def run(v, dets):
    ns["history"] = []
    if "_last_good" in ns: ns["_last_good"] = None
    found = ns["my_filter"](v, [dict(d, box=list(d["box"])) for d in dets])
    cmds = ns["my_control"](found, {})
    return found, run_app.verdict([cmds] if isinstance(cmds, str) else list(cmds or []))


rows = []
def do(tag, group, hz, key, truth, path, dets):
    v = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    found, got = run(v, dets)
    ok = got == truth
    r = {"tag": tag, "group": group, "hz": hz, "key": key, "truth": truth, "got": got, "ok": ok,
         "match": float(found[0]["match"]) if found else 0.0, "bright": float(v.mean())}
    rows.append(r)
    if ok:
        cv2.imwrite(str(OUT / f"{tag}.jpg"), cv2.cvtColor(ns["my_draw"](v, found, {}), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

# 1) แคชของ Neon
NC = ROOT / "neon/scratch/owl_cache"
idx = json.load(open(NC / "index.json", encoding="utf8"))
for x in idx["splits"]:
    if x["split"] not in ("harsh_suite", "white_light_mono", "real_spot", "white_glare_shadow"): continue
    hz = x.get("colour") or x["split"]
    do(f'n_{x["split"]}_{x["id"]:05d}', x["split"], hz, x["key"], x["truth"], NC / "imgs" / x["img"], x["dets_v5"])

# 2) prac_harsh ของ Gemini (8 ด่านไม่ใช่สี)
GC = ROOT / "round2_gemini/scratch/cache"
skipped = 0
for x in json.load(open(GC / "index.json", encoding="utf8")):
    if x["split"] != "prac_harsh": continue
    v = cv2.cvtColor(cv2.imread(str(GC / x["img_path"])), cv2.COLOR_BGR2RGB)
    if not np.array_equal(ns["my_preprocess"](v.copy()), v):
        skipped += 1; continue           # v5 จะแก้แสงก่อน OWLv2 แต่กรอบในแคชมาจากภาพดิบ จึงไม่ใช้
    do(f'g_{x["hazard"]}_{x["idx"]:05d}', "prac_harsh", x["hazard"], x["key"], x["truth"], GC / x["img_path"], x["dets"])

json.dump(rows, open(OUT / "rows.json", "w", encoding="utf8"), ensure_ascii=False, indent=0)
print("images", len(rows), "correct (saved)", sum(r["ok"] for r in rows), "prac_harsh skipped (light_fix on)", skipped)
