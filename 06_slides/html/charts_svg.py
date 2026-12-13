"""Draws the deck charts as inline SVG in the deck's own colours and writes them into deck_v3_magazine.html.
The numbers are the same as figures_slides/make_charts.py (each source is noted there).
Run: python -X utf8 charts_svg.py   (re-run after editing the colours or data below)
In the HTML each chart sits between <!--chartN--> and <!--/chartN-->."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = HERE / "deck_v3_magazine.html"

# deck colours
INK, SOFT, MUTE, LINE = "#141414", "#333333", "#6b6b6b", "#dcdcdc"
BRICK, TAN, DANGER = "#b8322a", "#b4b4b4", "#e0322b"
CH = {"R": "#e0322b", "G": "#22a447", "B": "#2563eb"}   # literal camera channels (each bar also carries its letter)
FONT = "IBM Plex Sans Thai, Leelawadee UI, sans-serif"


def t(x, y, s, size=14, fill=MUTE, anchor="start", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def bar_v(x, y0, w, h, color, r=3):
    """vertical bar anchored on the baseline y0, rounded top only"""
    if h <= 0:
        return ""
    r = min(r, h, w / 2)
    y = y0 - h
    return (f'<path d="M{x:.1f},{y0:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y0:.1f} Z" fill="{color}"/>')


def bar_h(x0, y, w, h, color, r=3, round_end=True):
    if w <= 0:
        return ""
    if not round_end:
        return f'<rect x="{x0:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}"/>'
    r = min(r, w, h / 2)
    x = x0 + w
    return (f'<path d="M{x0:.1f},{y:.1f} H{x - r:.1f} Q{x:.1f},{y:.1f} {x:.1f},{y + r:.1f} V{y + h - r:.1f} '
            f'Q{x:.1f},{y + h:.1f} {x - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{color}"/>')


def svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="{FONT}" style="display:block">{body}</svg>')


def swatch(x, y, color, label):
    return f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="3" fill="{color}"/>' + t(x + 20, y, label, 14, SOFT)


# ---------- chart 1: extra light per channel, 9 real photos (neon/FROM_CLAUDE.md 2b) ----------
def chart1(W=736, H=414):
    photos = ["43299", "43302", "43297", "43304", "43296", "43298", "43300", "43301", "43303"]
    look = ["ไฟแดง", "ไฟแดง", "ไฟเขียว", "ไฟเขียว", "ไฟม่วง*", "ไฟม่วง*", "ไฟม่วง*", "ไฟม่วง*", "ไฟม่วง*"]
    extra = {"R": [0.29, 0.27, 0, 0, 0, 0, 0, 0, 0],
             "G": [0, 0, 0.37, 0.29, 0, 0, 0, 0, 0],
             "B": [0, 0, 0.04, 0, 0.69, 0.57, 0.67, 0.65, 0.50]}
    L, R, T, B = 58, 8, 66, 54
    pw, ph = W - L - R, H - T - B
    y0 = T + ph
    ymax = 0.8
    sy = lambda v: ph * v / ymax
    o = []
    for g in (0, 0.2, 0.4, 0.6, 0.8):
        y = y0 - sy(g)
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LINE}" stroke-width="1"/>')
        o.append(t(L - 8, y + 5, f"{g:.1f}", 14, MUTE, "end"))
    o.append(t(14, T + ph / 2, "แสงที่เพิ่ม ÷ แสงห้อง", 14, MUTE, "middle", extra=f'transform="rotate(-90 14 {T + ph / 2:.1f})"'))
    gw = pw / len(photos)
    bw = 30
    for i, p in enumerate(photos):
        cx = L + gw * (i + 0.5)
        chans = [c for c in "RGB" if extra[c][i] > 0]
        x = cx - (len(chans) * bw + (len(chans) - 1) * 4) / 2
        for c in chans:
            v = extra[c][i]
            o.append(bar_v(x, y0, bw, sy(v), CH[c]))
            if v >= 0.2:
                o.append(t(x + bw / 2, y0 - sy(v) - 7, f"+{v:.2f}", 14, INK, "middle", 600))
                o.append(t(x + bw / 2, y0 - sy(v) + 18, c, 14, "#fff", "middle", 700))
            x += bw + 4
        o.append(t(cx, y0 + 20, look[i], 14, SOFT, "middle"))
        o.append(t(cx, y0 + 38, p, 14, MUTE, "middle"))
    o.append(f'<line x1="{L}" x2="{W - R}" y1="{y0}" y2="{y0}" stroke="{INK}" stroke-width="1"/>')
    lx = L
    for c, name in (("R", "ช่อง R"), ("G", "ช่อง G"), ("B", "ช่อง B")):
        o.append(swatch(lx, 18, CH[c], name)); lx += 92
    o.append(t(lx + 6, 18, "· ตัวอักษรบนแท่ง = ช่องสีของกล้อง", 14, MUTE))
    o.append(t(L, 42, "*ไฟม่วงที่ตาเห็น คือไฟน้ำเงินบนโต๊ะไม้สีน้ำตาลแดง · ไฟเขียวรั่วเข้าช่อง B นิดเดียว (+0.04)", 14, MUTE))
    return svg(W, H, "".join(o))


# ---------- chart 2: simulated conditions, v4 vs v5 (READY.md, neon/results.jsonl) ----------
def chart2(W=360, H=214):
    conds = ["ปกติ", "หน้างาน", "ไฟสีกลาง", "ไฟสีจัด"]
    v4 = [(20, 20), (160, 160), (94, 140), (46, 140)]
    v5 = [(20, 20), (160, 160), (140, 140), (135, 140)]
    L, R, T, B = 8, 8, 44, 30
    pw, ph = W - L - R, H - T - B
    y0 = T + ph
    sy = lambda v: ph * v / 112
    o = [f'<line x1="{L}" x2="{W - R}" y1="{y0 - sy(100):.1f}" y2="{y0 - sy(100):.1f}" stroke="{LINE}" stroke-dasharray="3 3"/>']
    gw = pw / 4
    bw = 26
    for i, c in enumerate(conds):
        cx = L + gw * (i + 0.5)
        for k, (data, col) in enumerate(((v4, TAN), (v5, BRICK))):
            a, n = data[i]
            pct = 100 * a / n
            x = cx - bw - 2 + k * (bw + 4)
            o.append(bar_v(x, y0, bw, sy(pct), col))
            o.append(t(x + bw / 2, y0 - sy(pct) - 6, f"{pct:.0f}", 14, INK, "middle", 600))
        o.append(t(cx, y0 + 20, c, 14, SOFT, "middle"))
    o.append(f'<line x1="{L}" x2="{W - R}" y1="{y0}" y2="{y0}" stroke="{INK}" stroke-width="1"/>')
    o.append(swatch(L, 16, TAN, "v4 ก่อนแก้แสง"))
    o.append(swatch(L + 140, 16, BRICK, "v5 แก้แสงแล้ว"))
    o.append(t(W - R, 16, "% ตอบถูก", 14, MUTE, "end"))
    return svg(W, H, "".join(o))


# ---------- chart 3: 25 real phone photos (READY.md, real_photos/run_slop_crop.py) ----------
def chart3(W=736, H=414):
    rows = [("v4", 16, 0), ("v5", 21, 2), ("v5b", 23, 0)]
    L, R, T, B = 58, 110, 20, 74
    pw, ph = W - L - R, H - T - B
    sx = lambda v: pw * v / 25
    o = []
    for g in (0, 5, 10, 15, 20, 25):
        x = L + sx(g)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T + ph}" stroke="{LINE}"/>')
        o.append(t(x, T + ph + 20, str(g), 14, MUTE, "middle"))
    bh = 58
    step = ph / 3
    for i, (name, right, ngok) in enumerate(rows):
        y = T + step * i + (step - bh) / 2
        safe = 25 - right - ngok
        x = L
        o.append(bar_h(x, y, sx(right) - 1, bh, SOFT, round_end=False)); x += sx(right) + 1
        o.append(bar_h(x, y, sx(safe) - 1, bh, TAN, round_end=ngok == 0)); x += sx(safe) + 1
        if ngok:
            o.append(bar_h(x, y, sx(ngok) - 1, bh, DANGER))
        o.append(t(L + sx(right) / 2, y + bh / 2 + 7, f"{right}/25", 20, "#fff", "middle", 700))
        o.append(t(L - 12, y + bh / 2 + 7, name, 20, INK, "end", 700 if name == "v5b" else 500))
        o.append(t(L + pw + 14, y + bh / 2 + 6, f"NG→OK {ngok}", 16, DANGER if ngok else MUTE, "start", 700 if ngok else 400))
    ly = H - 16
    o.append(swatch(L, ly, SOFT, "ตอบถูก"))
    o.append(swatch(L + 96, ly, TAN, "ผิดแบบปลอดภัย (ไม่หลุดเป็น OK)"))
    o.append(swatch(L + 350, ly, DANGER, "บอร์ดเสียหลุดเป็น OK"))
    return svg(W, H, "".join(o))


# ---------- chart 4: unseen VisA test split, v4 (READY.md) ----------
def chart4(W=680, H=383):
    rows = [("ภาพตรง", 100.0), ("พื้นขาว", 99.6), ("จำลองหน้างาน", 99.4), ("พื้นขาว + เงา", 98.8), ("พื้นขาว + เงา + แสงสะท้อน", 94.3)]
    L, R, T, B = 196, 70, 10, 44
    pw, ph = W - L - R, H - T - B
    sx = lambda v: pw * v / 100
    o = []
    for g in (0, 25, 50, 75, 100):
        x = L + sx(g)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T + ph}" stroke="{LINE}"/>')
        o.append(t(x, T + ph + 20, f"{g}%", 14, MUTE, "middle"))
    step = ph / len(rows)
    bh = 34
    for i, (name, v) in enumerate(rows):
        y = T + step * i + (step - bh) / 2
        o.append(bar_h(L, y, sx(v), bh, BRICK if i == len(rows) - 1 else SOFT))
        o.append(t(L - 12, y + bh / 2 + 5, name, 15, INK, "end"))
        o.append(t(L + sx(v) + 8, y + bh / 2 + 6, f"{v:.1f}%", 16, INK, "start", 600))
    return svg(W, H, "".join(o))



# ---------- chart 5: real phone photos 25, v4/v5/v5b (READY.md, real_photos/run_slop_crop.py) ----------
def chart5(W=736, H=372):
    rows = [("v4", "ยังไม่แก้แสง", 16, 0), ("v5", "แก้แสงทั้งภาพ", 21, 2), ("v8", "แก้แสงทีละบริเวณ", 25, 0)]  # v8 = data/real25_v8.log
    LX, BX, BW, CX = 0, 200, 340, 590          # ชื่อ · แท่ง · คอลัมน์หลุดเป็น OK
    T, RH, BH = 46, 104, 46
    o = [t(BX, 22, "ตอบถูก (จาก 25 รูป)", 15, MUTE), t(CX, 22, "บอร์ดเสียหลุดเป็น OK", 15, MUTE),
         f'<line x1="0" x2="{W}" y1="34" y2="34" stroke="{INK}"/>']
    for i, (v, sub, ok, bad) in enumerate(rows):
        y = T + i * RH + 14
        best = v == "v8"
        o.append(t(LX, y + 26, v, 30, INK, "start", 800, 'font-family="Noto Serif, serif"'))
        o.append(t(LX, y + 50, sub, 14, MUTE))
        o.append(f'<rect x="{BX}" y="{y}" width="{BW}" height="{BH}" rx="4" fill="#efefef"/>')
        o.append(bar_h(BX, y, BW * ok / 25, BH, BRICK if best else SOFT, 4))
        o.append(t(BX + BW * ok / 25 - 12, y + 32, str(ok), 24, "#fff", "end", 800, 'font-family="Noto Serif, serif"'))
        if bad:
            for k in range(bad):
                o.append(f'<rect x="{CX + k * 30}" y="{y + 4}" width="22" height="30" rx="3" fill="{BRICK}"/>')
                o.append(t(CX + k * 30 + 11, y + 25, "!", 16, "#fff", "middle", 800))
            o.append(t(CX + bad * 30 + 6, y + 30, f"{bad} ใบ", 22, BRICK, "start", 800))
        else:
            o.append(t(CX, y + 32, "0", 30, INK, "start", 800, 'font-family="Noto Serif, serif"'))
        if i < 2:
            o.append(f'<line x1="0" x2="{W}" y1="{T + (i + 1) * RH}" y2="{T + (i + 1) * RH}" stroke="{LINE}"/>')
    return svg(W, H, "".join(o))

CHARTS = {5: chart5()}  # chart1 เอาออกจาก deck แล้ว (หน้า 5 ทำให้เรียบ) เก็บโค้ดไว้ตอบคำถาม

if __name__ == "__main__":
    s = DECK.read_text(encoding="utf8")
    for k, body in CHARTS.items():
        pat = re.compile(rf"<!--chart{k}-->.*?<!--/chart{k}-->", re.S)
        assert pat.search(s), f"marker chart{k} missing"
        s = pat.sub(lambda m: f"<!--chart{k}-->{body}<!--/chart{k}-->", s)
    DECK.write_text(s, encoding="utf8")
    print("wrote", ", ".join(f"chart{k}" for k in CHARTS))
