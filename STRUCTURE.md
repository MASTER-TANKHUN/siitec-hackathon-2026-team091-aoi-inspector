# STRUCTURE: แผนผังโฟลเดอร์

ขนาดและจำนวนไฟล์นับตอนสร้าง (13 ธ.ค. 2569) · ลงลึก 2 ชั้น

```
.gitignore
01_round1/  (155 ไฟล์, 22.3 MB)
  docs/  (4 ไฟล์, 0.0 MB)
  presentation/  (53 ไฟล์, 13.2 MB)
  rc1/  (40 ไฟล์, 0.2 MB)
  README.md
  submit_v9/  (25 ไฟล์, 8.5 MB)
  submitted_json/  (5 ไฟล์, 0.3 MB)
  tools/  (27 ไฟล์, 0.1 MB)
02_finals_entry/  (28 ไฟล์, 1.7 MB)
  history/  (24 ไฟล์, 1.4 MB)
  README.md
  v8d_submitted/  (3 ไฟล์, 0.4 MB)
03_finals_tools/  (322 ไฟล์, 25.5 MB)
  capture_app/  (2 ไฟล์, 0.0 MB)
  colab_visa/  (2 ไฟล์, 0.2 MB)
  docs_explain/  (14 ไฟล์, 4.8 MB)
  judge_sim/  (3 ไฟล์, 0.2 MB)
  local_arc/  (4 ไฟล์, 0.0 MB)
  README.md
  real_photos/  (181 ไฟล์, 10.6 MB)
  round2_work/  (112 ไฟล์, 9.6 MB)
  snap_app/  (3 ไฟล์, 0.0 MB)
04_ai_agents/  (131 ไฟล์, 2.4 MB)
  astra_v7/  (22 ไฟล์, 0.8 MB)
  Gemini_Extra_Lead/  (6 ไฟล์, 0.1 MB)
  neon_gemini_v6_v8/  (84 ไฟล์, 1.3 MB)
  README.md
  round2_gemini_v4/  (18 ไฟล์, 0.2 MB)
05_results/  (76 ไฟล์, 10.2 MB)
  figures/  (24 ไฟล์, 8.4 MB)
  figures_slides/  (10 ไฟล์, 0.8 MB)
  logs/  (34 ไฟล์, 0.9 MB)
  notes/  (7 ไฟล์, 0.1 MB)
  README.md
06_slides/  (115 ไฟล์, 12.3 MB)
  final/  (2 ไฟล์, 4.5 MB)
  html/  (112 ไฟล์, 7.9 MB)
  README.md
README.md
REPORT_TH.md
assets/  (ภาพประกอบหน้า README)
```

อ่านตามลำดับ: `README.md` (หน้าโชว์) → `REPORT_TH.md` (รายงานเต็ม) → `02_finals_entry/` → `05_results/notes/READY.md` → `03_finals_tools/` → `04_ai_agents/` → `01_round1/`

## สิ่งที่ตั้งใจไม่ใส่
| ของ | เหตุผล |
|---|---|
| repo ผู้จัด (`round2_official/`, `02_official/`), โค้ดตัวอย่าง v0, รูปฝึก, โลโก้ | เป็นของผู้จัด ดูที่ [round1](https://github.com/SIITec-Hackathon-2026/round1) · [round2](https://github.com/SIITec-Hackathon-2026/round2) |
| ชุดภาพ VisA เต็ม (~929 MB) | ดาวน์โหลดได้จาก amazon-science/spot-diff (CC BY 4.0) |
| cache OWLv2 (`04_owl_cache` 6.4 GB, `scratch/` ของ agent ~1.8 GB, `rc1/cand_cache`) | ใหญ่และสร้างใหม่ได้ |
| คลิปรอบ 1 (388 MB) | เกินลิมิตไฟล์ GitHub 100 MB |
| รูปมือถือในงาน (`Downloads/slop`), หน้า `arsenal/` | ยังไม่ได้ตรวจทุกภาพว่ามีคนอื่นหรือของทีมอื่นในภาพ |
| `07_docs/` (บันทึกการทำงาน, ภาพแชต, memory ของ AI) | บันทึกภายใน อาจมีข้อมูลส่วนตัว |
| deck/สไลด์รุ่นเก่าและไฟล์ backup ใน `slides_draft/` | ซ้ำกับฉบับสุดท้าย |
