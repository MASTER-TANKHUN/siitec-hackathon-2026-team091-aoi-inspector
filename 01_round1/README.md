# 01_round1: รอบ 1 (ออนไลน์, ส่ง 8 ธ.ค. 2569)

โจทย์: ตรวจตำหนิบนชิ้นงาน 3 หมวด (ขวด, เฮเซลนัท, น็อตโลหะ จาก MVTec AD) ด้วย OWLv2 กรอบทุกกรอบต้องมาจาก OWLv2 ส่วน OpenCV ทำได้แค่เลือกกรอบ

| โฟลเดอร์ | เนื้อหา |
|---|---|
| `submit_v9/` | ตัวส่งรอบ 1 (v9): `script.py`, `prompts.txt`, `LOG.md` (บันทึกทุกการทดลอง พร้อมเกณฑ์รับ/ไม่รับ), `probes/`, `figs/` |
| `submitted_json/` | ไฟล์ .json รอบ 1 ทุกเวอร์ชันที่เคยสร้าง (รวมรุ่นที่ผิดกติกาเพราะให้ OpenCV ตีกรอบเอง ซึ่งต้องรื้อ) |
| `rc1/` | ผู้สมัครหลังรอบ 1: สแกนเกณฑ์บนภาพหมุน 5 ทิศ (ไม่ได้ส่ง ยังไม่ได้ยืนยันบน Colab) |
| `tools/onsite/` | เครื่องมือหน้างาน: ชุดข้อมูลใหม่ + OWLv2 + แยกประเภทจุดผิดอัตโนมัติ (`onsite.py -h`) |
| `tools/hw/` | กล้อง → AI → PASS/REJECT/REVIEW → Arduino servo + log (`python -m pytest -q hw/tests`) |
| `tools/toolkit/` | `cvlib.py` ฟังก์ชัน OpenCV ใช้ซ้ำ (หมุนสมมาตร, คลี่วงแหวน, e_tan, Frangi, สีเพี้ยน Lab) |
| `docs/` | `PLAYBOOK.md`, `KNOWLEDGE.md` (บทเรียนรอบ 1), `MATH_BEHIND.md` (คณิตศาสตร์ที่ใช้), `WORKFLOW.md` |
| `presentation/` | เนื้อหาคลิปรอบ 1 (`PRESENTATION.md`, `SCRIPT_TH.md`, `numbers.json`, ภาพนิ่ง `stills/`) |

ผล v9: **0.994** บน Colab T4 (126 TP / 0 FP / 2 FN) · หมุน 5 แบบ 0.912 · ภาพใหม่ที่ล็อกไว้ 0.664 (ที่มา: `presentation/PRESENTATION.md` ตารางข้อ 1, `submit_v9/LOG.md`)

ไม่ได้ใส่: คลิปรอบ 1 (388 MB เกินลิมิต GitHub 100 MB), ชุดข้อมูลและโค้ดของผู้จัด (ดู [SIITec-Hackathon-2026/round1](https://github.com/SIITec-Hackathon-2026/round1)), cache OWLv2 (`rc1/cand_cache`, `04_owl_cache` 6.4 GB)
สคริปต์บางตัวอ้าง path เดิมของเครื่องทีม (`D:/_siit_hack2026`) จึงรันตรง ๆ ไม่ได้ ต้องแก้ path

ภาพจาก MVTec AD: © MVTec Software GmbH, CC BY-NC-SA 4.0 (งานดัดแปลงในโฟลเดอร์นี้ใช้สัญญาเดียวกัน)
