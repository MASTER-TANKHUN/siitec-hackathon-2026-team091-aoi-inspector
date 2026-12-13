# 05_results: log ผล กราฟ และบันทึก

| ที่ | เนื้อหา |
|---|---|
| `notes/READY.md` | **บันทึกสถานะหลัก** §1–19: ทุกการตรวจซ้ำ ทุกการเปลี่ยนตัวส่ง พร้อมเวลาและที่มา |
| `notes/QA_judge.md` | โพยตอบกรรมการ 5 ข้อ (ตัวเลข 676/702 ฯลฯ) |
| `notes/PRESENT_PLAN.md`, `PRESLIDE.md`, `preslide_from_neon.md` | แผนนำเสนอ + ตารางผลรุ่นแรก ๆ (v0–v4) |
| `notes/RULES_FINAL.md` | กติการอบชิงที่สรุปจากคู่มือ |
| `notes/00_START_HERE.md` | คู่มือชุดรอบชิงฉบับคืนก่อนแข่ง (ตอนนั้นตัวส่งยังเป็น v4) |
| `logs/v8_check/` | log ที่ Claude รันตรวจ v8: รูปฝึก, VisA test, รูปจริง 25, แท่น+ไฟ 147, สลับการ์ด, แคช 834 เฟรม (`cache_pp_v8.log`) |
| `logs/slides_data/` | log ที่ใช้ทำตัวเลขบนสไลด์: `rig_light_v8.log`, `rig_normal_v8.log`, `rig_rot_v8.log`, `light_strong_v8_v5.log`, `nm_plain.log`, `real25_v8.log` · `v8_snap_2156/` = สำเนา v8 ที่ใช้รัน |
| `figures_slides/` | กราฟสไลด์ + `make_charts.py` (ตัวเลขทุกตัวมีที่มาในโค้ด) · `chart5_threshold_v8d.png` + `sep_v8d/` (คะแนนทุกชิ้นของ v8d บน VisA train 3,036 ภาพ) |
| `figures/` | ภาพประกอบ: golden board, pipeline, OWLv2 probe, ทำไม v2 พัง, ฯลฯ |

หมายเหตุ: log บางไฟล์มี path ของ scratchpad บนเครื่องทีม (`C:/Users/USER/AppData/...`) เพราะรันจากที่นั่นแล้วคัดลอกมา
