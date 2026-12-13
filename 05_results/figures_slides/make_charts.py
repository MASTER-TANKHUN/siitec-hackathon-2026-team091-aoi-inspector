"""Slide charts for the finals pitch (team 091). Every number below is copied from a logged run; the source is on each line.
Run: python -X utf8 make_charts.py   -> PNGs (1600x900) next to this file."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": ["Leelawadee UI", "Segoe UI Symbol", "Segoe UI"], "font.size": 20, "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated, light mode)
CH = {"R": "#ec4647", "G": "#008a17", "B": "#257de0"}  # colour channels (validated as a set)
GRAY, CRIT = "#b4b4b4", "#d12d2e"


def frame(ax, title, sub):
    ax.set_title(title, loc="left", fontsize=30, color=INK, pad=46, fontweight="bold")
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=18, color=INK2, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)


def save(fig, name, note):
    fig.text(0.012, 0.015, note, fontsize=13, color=INK2)
    fig.savefig(HERE / name, dpi=100, facecolor="white"); plt.close(fig); print("saved", name)


# 1) Physics of the attack light. Source: neon/FROM_CLAUDE.md section 2b (extra light / room light, desk band next to the card)
photos = ["43299", "43302", "43297", "43304", "43296", "43298", "43300", "43301", "43303"]
look = ["แดง", "แดง", "เขียว", "เขียว", "ม่วง*", "ม่วง*", "ม่วง*", "ม่วง*", "ม่วง*"]
extra = {"R": [0.29, 0.27, 0, 0, 0, 0, 0, 0, 0],
         "G": [0, 0, 0.37, 0.29, 0, 0, 0, 0, 0],
         "B": [0, 0, 0.04, 0, 0.69, 0.57, 0.67, 0.65, 0.50]}
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.17)
x = np.arange(len(photos)); w = 0.26
for k, c in enumerate("RGB"):
    v = np.array(extra[c]); xs = x + (k - 1) * (w + 0.02)
    ax.bar(xs, v, w, color=CH[c], label={"R": "แดง (R)", "G": "เขียว (G)", "B": "น้ำเงิน (B)"}[c], lw=0)
    for xi, vi in zip(xs, v):
        if vi >= 0.2:
            ax.text(xi, vi + 0.012, f"+{vi:.2f}", ha="center", fontsize=15, color=INK)
ax.set_xticks(x, [f"{p}\nไฟ{l}" for p, l in zip(photos, look)], fontsize=15)
ax.set_ylabel("แสงที่เพิ่ม ÷ แสงห้อง"); ax.set_ylim(0, 0.8)
ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=17, title="ช่องสีของกล้อง", title_fontsize=15)
frame(ax, "ไฟโจมตีเพิ่มแสงแค่ช่องสีเดียว", "วัดจากรูปถ่ายจริง 9 รูปที่ส่องไฟ LED · แถบพื้นโต๊ะข้างการ์ด เทียบกับรูปที่ไม่ส่องไฟ")
save(fig, "chart1_light_physics.png",
     "* ม่วงที่ตาเห็น = ไฟน้ำเงินบนโต๊ะไม้สีน้ำตาลแดง · ไฟในรูปชุดนี้คือไฟมือถือ (LED RGB เหมือนหลอดของผู้จัด) · ที่มา: neon/FROM_CLAUDE.md")

# 2) Simulated contest conditions, practice pictures. Source: READY.md + neon/results.jsonl (v5 = entry rows 11:49) + GEMINI.md table
conds = ["ภาพปกติ\n(20 ภาพ)", "จำลองหน้างาน\n(160 ภาพ)", "ไฟสีปานกลาง\n(140 ภาพ)", "ไฟสีจัด\n(140 ภาพ)"]
v4 = [(20, 20), (160, 160), (94, 140), (46, 140)]
v5 = [(20, 20), (160, 160), (140, 140), (135, 140)]
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.15)
x = np.arange(len(conds)); w = 0.34
for k, (name, data, col) in enumerate((("v4 (ก่อนแก้แสง)", v4, S1), ("v5 (แก้แสงแล้ว)", v5, S2))):
    pct = [100 * a / n for a, n in data]; xs = x + (k - 0.5) * (w + 0.03)
    ax.bar(xs, pct, w, color=col, label=name, lw=0)
    for xi, p, (a, n) in zip(xs, pct, data):
        ax.text(xi, p + 1.5, f"{p:.0f}%\n{a}/{n}", ha="center", fontsize=16, color=INK)
ax.set_xticks(x, conds, fontsize=18); ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("ตอบถูก (%)")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.13), frameon=False, ncol=2, fontsize=18)
frame(ax, "ไฟสีทำให้ระบบเดิมพัง · ตัวแก้แสงกู้คืน", "รูปฝึกของผู้จัด 20 รูป × สภาพจำลอง (ไฟ 7 สี: แดง เขียว น้ำเงิน เหลือง ม่วง ฟ้า ขาว)")
save(fig, "chart2_light_sim.png", "ภาพปกติตัวแก้แสงไม่แตะเลย: เช็ก 3,213 ภาพ เปลี่ยน 0 ภาพ · ที่มา: READY.md, neon/results.jsonl")

# 3) 25 real phone photos, snapshot. Source: READY.md real-photo table (real_photos/run_slop_crop.py)
names = ["v4", "v5", "v5b"]
right = np.array([16, 21, 23]); ng_ok = np.array([0, 2, 0]); wrong_safe = 25 - right - ng_ok
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.14)
y = np.arange(len(names))[::-1]; h = 0.5
ax.barh(y, right, h, color=S1, label="ตอบถูก", lw=0)
ax.barh(y, wrong_safe, h, left=right + 0.15, color=GRAY, label="ผิดแบบปลอดภัย (ไม่หลุดเป็น OK)", lw=0)
ax.barh(y, ng_ok, h, left=right + wrong_safe + 0.3, color=CRIT, label="บอร์ดเสียหลุดเป็น OK (อันตราย)", lw=0)
for yi, r, b in zip(y, right, ng_ok):
    ax.text(r / 2, yi, f"{r}/25", ha="center", va="center", fontsize=22, color="white", fontweight="bold")
    ax.text(25.6, yi, f"NG→OK {b}", va="center", fontsize=19, color=CRIT if b else INK2, fontweight="bold" if b else None)
ax.set_yticks(y, names, fontsize=24); ax.set_xlim(0, 29); ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False, ncol=3, fontsize=16)
frame(ax, "รูปถ่ายการ์ดจริง 25 รูป", "ถ่ายด้วยมือถือ แสงห้อง 16 รูป + ส่องไฟสี 9 รูป · ตัดภาพแบบกล้องบนขาตั้ง แล้วตัดสินทีละภาพ")
ax.spines["left"].set_visible(False)
save(fig, "chart3_real_photos.png", "v5 แก้แสงทั้งภาพ → ทำงานผิดจังหวะกับกล้องมือถือที่อมฟ้าเอง · v5b ตัดสินสองภาพ ภาพไหนเห็นชิ้นหาย = NG · ที่มา: READY.md")

# 4) Unseen VisA test split (1,011 pictures), v4. Source: READY.md section 1 / GEMINI.md section 3 (Claude's final check)
conds = ["ภาพตรง", "พื้นขาว", "จำลองหน้างาน", "พื้นขาว + เงา", "พื้นขาว + เงา\n+ แสงสะท้อน"]
acc = [100.0, 99.6, 99.4, 98.8, 94.3]
fig, ax = plt.subplots(figsize=(16, 9)); fig.subplots_adjust(left=0.20, right=0.95, top=0.80, bottom=0.12)
y = np.arange(len(conds))[::-1]
ax.barh(y, acc, 0.55, color=S1, lw=0)
for yi, a in zip(y, acc):
    ax.text(a + 0.8, yi, f"{a:.1f}%", va="center", fontsize=22, color=INK)
ax.set_yticks(y, conds, fontsize=20); ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100])
ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
ax.set_xlabel("ตอบถูก (%)")
frame(ax, "ภาพที่ระบบไม่เคยเห็นเลย 1,011 ภาพ", "ชุด test ของ VisA: แยกไว้ตั้งแต่แรก ไม่ใช้ตั้งเกณฑ์ (ระบบ v4)")
save(fig, "chart4_visa_unseen.png", "แสงสะท้อนเป็นจุดอ่อนที่เหลือ (94.3%) · ที่มา: READY.md")
