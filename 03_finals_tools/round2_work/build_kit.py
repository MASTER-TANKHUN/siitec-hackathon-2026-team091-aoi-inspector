"""Pack final_kit_2: ENTRY json, before/after chart, results table, copy tools/figures/docs. Run from round2_work."""
import json, shutil, subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Leelawadee UI"
W = Path(".").resolve()
K = W.parent / "final_kit_2"
R = [json.loads(l) for l in open("results.jsonl", encoding="utf-8")]


def last(entry, src, s):
    m = [r for r in R if r["entry"] == entry and r["src"] == src and abs(r["strength"] - s) < 1e-9]
    return m[-1] if m else None


rows = [("v0 โค้ดตั้งต้นผู้จัด", "versions/v0_official_template"), ("v2 กฎสี/รูปทรง", "versions/v2_color_rules"), ("v3 golden board (AOI)", "entry"), ("v4 golden board + Neon (ตัวส่ง)", "../round2_gemini/candidates/v4_aoi_full")]
cols = [("รูปฝึก\nภาพตรง", "practice", 0.0), ("รูปฝึก\nจำลองหน้างาน", "practice", 1.0),
        ("VisA test\nภาพตรง", "test", 0.0), ("VisA test\nจำลองหน้างาน", "test", 1.0)]
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=130)
w = 0.2
table = ["| เวอร์ชัน | " + " | ".join(c[0].replace("\n", " ") for c in cols) + " |", "|---|" + "---|" * len(cols)]
for i, (name, e) in enumerate(rows):
    vals = [(last(e, src, s) or {}).get("acc", 0) * 100 for _, src, s in cols]
    bars = ax.bar([j + (i - 1.5) * w for j in range(len(cols))], vals, w, label=name,
                  color=["#bbbbbb", "#f0a35e", "#7fbf8f", "#1b6e3a"][i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    table.append(f"| {name} | " + " | ".join(f"{v:.1f}%" for v in vals) + " |")
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols]); ax.set_ylim(0, 110)
ax.set_ylabel("ไฟถูก (%)"); ax.legend(loc="upper left", fontsize=10); ax.grid(axis="y", alpha=0.25)
ax.set_title("ก่อน-หลัง: ภาพจำลองหน้างาน = พิมพ์บนการ์ด วางใต้เว็บแคม (หมุน เอียง แสง สีซีด เบลอ)", fontsize=12)
fig.tight_layout(); fig.savefig("figures/before_after.png")
Path("figures/results_table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
print("\n".join(table))

subprocess.run(["python", "make_json.py", "versions/v4_neon", "siitec_round2_091.json"], check=True)
subprocess.run(["python", "make_json.py", "versions/v3_golden_board", "siitec_round2_091_v3_backup.json"], check=True)
(K / "ENTRY").mkdir(parents=True, exist_ok=True)
for f in ("versions/v4_neon/prompts.txt", "versions/v4_neon/script.py", "siitec_round2_091.json", "siitec_round2_091_v3_backup.json"):
    shutil.copy(f, K / "ENTRY" / Path(f).name)
shutil.copytree("figures", K / "figures", dirs_exist_ok=True)
shutil.copy("KIT_README.md", K / "00_START_HERE.md")
shutil.copy("PRESLIDE.md", K / "PRESLIDE.md")
ign = shutil.ignore_patterns("__pycache__", "stress_bad", "tbad", "lowm", ".gpu.lock", "*.bak")
shutil.copytree(".", K / "round2_work", ignore=ign, dirs_exist_ok=True)
shutil.copytree(W.parent / "round2_gemini", K / "round2_gemini", ignore=shutil.ignore_patterns("__pycache__", ".gpu.lock"), dirs_exist_ok=True)
print("kit ok:", K)
