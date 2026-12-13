"""หน้า 'ผนังไฟ 7 สี': การ์ดจริง 20 ใบ (กล้องจริง rig_20261212_1435_normal ตัด 05_OK_1 ที่ซ้ำ) x ไฟจำลอง 7 สี (real_photos/light_sim.py)
ผลต่อภาพ = คอลัมน์แรก (../ENTRY = v5) ใน data/rig_light.log (คัดลอกจากผลรันของ Claude 12 ธ.ค. 15:27)
รัน: python -X utf8 make_wall.py [log] [out] -> ภาพผนัง + พิมพ์สรุป
v8: python -X utf8 make_wall.py data/rig_light_v8.log img/wall.jpg  (คอลัมน์แรก = data/v8_snap_2156, รัน 12 ธ.ค. 22:0x)
ถ้าถูกทุกภาพ จะไม่ทำภาพจาง (ไม่มีภาพผิดให้เน้น)"""
import sys
LOG = sys.argv[1] if len(sys.argv) > 1 else "data/rig_light.log"
OUTF = sys.argv[2] if len(sys.argv) > 2 else "img/wall.jpg"
import json, re, collections
from PIL import Image, ImageDraw
ROOT = "../real_photos/"
SIM = ROOT + "sim_bulb_rig_20261212_1435/"
labels = json.load(open(ROOT + "rig_20261212_1435_normal/labels.json", encoding="utf8"))["labels"]
ROWS = ["red", "yellow", "green", "cyan", "blue", "magenta", "white"]
res = {}
for l in open(LOG, encoding="utf8"):
    if "|" not in l or not re.match(r"^shot_", l):
        continue
    left, *pred = l.split("|"); f = left.split()
    res[(f[0], f[3])] = (f[1], f[2], pred[0].split()[0])      # shot,colour -> card, truth, v5 answer
shots = sorted((s for s in labels if s.startswith("shot_")), key=lambda s: labels[s])   # เรียงตามเลขการ์ด 01..20
TW, TH, G = 114, 88, 4                                        # 2x ของขนาดบนสไลด์
W = len(shots) * TW + (len(shots) - 1) * G; H = len(ROWS) * TH + (len(ROWS) - 1) * G
wall = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(wall)
right = 0; bad = []
all_right = all(res[k][1] == res[k][2] for k in res)
for r, col in enumerate(ROWS):
    for c, s in enumerate(shots):
        card, truth, ans = res[(s, col)]
        im = Image.open(SIM + f"{s}_{card}_{col}.jpg").convert("RGB").crop((40, 0, 600, 420)).resize((TW, TH), Image.LANCZOS)
        x, y = c * (TW + G), r * (TH + G); wall.paste(im, (x, y))
        if ans == truth:
            right += 1
            if not all_right: wall.paste(Image.blend(im, Image.new("RGB", im.size, "white"), 0.35), (x, y))
            continue
        ngok = truth != "ok" and ans == "ok"
        bad.append((card, col, truth, ans, ngok))
        d.rectangle([x, y, x + TW - 1, y + TH - 1], outline="#e0322b" if ngok else "#141414", width=7)
        d.rectangle([x + 7, y + 7, x + TW - 8, y + TH - 8], outline="white", width=2)
wall.save(OUTF, quality=88)
print("cards", [labels[s] for s in shots]); print("right", right, "/", len(shots) * len(ROWS))
for b in bad: print(b)
