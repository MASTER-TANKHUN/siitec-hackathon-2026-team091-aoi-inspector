"""mock หน้า golden board: ผลหมุนภาพจาก data/rig_rot_cpu.log (run_rig.py บน CPU, คอลัมน์แรก = ../ENTRY v5)
รัน: python -X utf8 tools/make_golden_mock.py -> golden_mock.html"""
import re
deck = open("deck_v3_magazine.html", encoding="utf8").read()
head = deck[:deck.index("<body>")]
res = {}
for l in open("data/rig_rot_cpu.log", encoding="utf8"):
    m = re.match(r"^(\S+_r\d{3})\s+(\S+)\s+exp\s+(\S+)\s+\|\s*(\S+)", l)
    if m: res[m.group(1)] = (m.group(3), m.group(4))
right = sum(e == g for e, g in res.values()); n = len(res)
ang = [0, 35, 90, 140, 180, 270]
def strip(card):
    cells = []
    for a in ang:
        k = f"{card}_r{a:03d}"; e, g = res.get(k, ("?", "?"))
        mark = '<b style="color:#22a447">✓</b>' if e == g else f'<b style="color:#e0322b">✗ {g}</b>'
        cells.append(f'<figure><img src="data/rig_rot/{k}.jpg"><figcaption>{a}° {mark}</figcaption></figure>')
    return "".join(cells)
slide = f'''<body>
<div class="slide">
  <div class="abs kick">บอร์ดต้นแบบ <span>· golden board</span></div>
  <div class="abs hd">หมุนการ์ดไปมุมไหน<br><em>ระบบยังเจอบอร์ดไหม?</em></div>
  <div class="abs" style="left:72px; top:232px; width:470px">
    <div class="gpx"><div class="gh">ความสว่าง (ขาวดำ)</div><div class="gh">ความเป็นสีน้ำเงิน</div>
      <img src="img/golden_front_gray.png"><img src="img/golden_front_blue.png">
      <img src="img/golden_back_gray.png"><img src="img/golden_back_blue.png">
      <img src="img/golden_irmod_gray.png"><img src="img/golden_irmod_blue.png">
      <img src="img/golden_fc75_gray.png"><img src="img/golden_fc75_blue.png"></div>
    <div class="dek" style="font-size:16px; margin-top:10px">แบบที่ใช้เทียบ: บอร์ด 4 แบบ แบบละ 2 แผ่น แผ่นละ 32×12 ช่อง<br>เป็นค่ากลางของภาพบอร์ดที่ครบทุกชิ้น ไม่มีการ์ดเสียสักใบ</div>
  </div>
  <div class="abs memeg"><img src="img/meme_golden_read.png"><div>my_filter ตอนอ่าน golden board</div></div>
  <div class="abs rot">
    <div class="label">กล้องจริง หมุนภาพ 6 มุม · การ์ด 07 ตะแกรงหาย</div>
    <div class="rs">{strip("07_NG")}</div>
    <div class="label" style="margin-top:10px">การ์ด 01 ชิปหาย</div>
    <div class="rs">{strip("01_NG")}</div>
  </div>
  <div class="abs" style="left:640px; top:560px; display:flex; align-items:center; gap:18px">
    <div class="big" style="font-size:64px; color:var(--brick)">{right}/{n}</div>
    <div class="dek" style="font-size:16px; line-height:1.5">ภาพที่ตอบถูก (v5) การ์ด 6 ใบ × 6 มุม<br>หาแนวเอียงของบอร์ด หมุนให้ตั้งตรง<br>แล้วลองกลับหัว กลับด้าน 4 แบบ</div>
  </div>
</div>
<style>
  .gpx {{ display:grid; grid-template-columns:1fr 1fr; gap:6px 8px; }} .gh {{ font-size:14px; color:var(--mute); }}
  .gpx img {{ width:100%; image-rendering:pixelated; border:1px solid var(--line); }}
  .memeg {{ left:1010px; top:34px; width:190px; transform:rotate(3deg); background:#fff; padding:5px 5px 6px; box-shadow:0 2px 8px rgba(0,0,0,.25); font-size:14px; text-align:center; color:#333; line-height:1.3; }}
  .memeg img {{ width:100%; margin-bottom:4px; }}
  .rot {{ left:640px; top:236px; width:568px; }}
  .rs {{ display:grid; grid-template-columns:repeat(6,1fr); gap:6px; }}
  .rs figure {{ margin:0; }}
  .rs img {{ width:100%; height:66px; object-fit:cover; border:1px solid var(--line); }}
  .rs figcaption {{ font-size:14px; padding-top:2px; }}
</style>
</body></html>'''
open("golden_mock.html", "w", encoding="utf8").write(head + slide)
print(right, n)
