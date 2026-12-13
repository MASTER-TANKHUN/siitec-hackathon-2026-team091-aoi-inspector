# 02_finals_entry: ตัวส่งรอบชิงและทุกรุ่นก่อนหน้า

## `v8d_submitted/` = ตัวที่ส่งจริง (13 ธ.ค. 2569 ~09:15)
- `siitec_round2_091.json`: ไฟล์ที่ปุ่ม **เปิด** ในแอปผู้จัดอ่าน · md5 `300901435030129da5a04d7752375bfa`
- `script.py`, `prompts.txt`: เนื้อหาเดียวกับใน JSON (ตรวจแล้ว: `script` และ `prompts_text` ใน JSON ตรงกับสองไฟล์นี้ทุกตัวอักษร)

## `history/` พัฒนาการ (รายละเอียดว่าแต่ละรุ่นเปลี่ยนอะไรและได้ผลเท่าไร ดู `REPORT_TH.md` ข้อ 3)
| รุ่น | สรุป |
|---|---|
| `v2_color_rules` | กฎสี/รูปทรง OpenCV (พังบนภาพจำลองหน้างาน 45.6%) |
| `v3_golden_board` | เริ่มแนว AOI: golden board + ตรวจทีละชิ้น (`script.py` จาก `round2_work/versions`, JSON คือตัวสำรอง v3 ที่ใช้จริง) |
| `v4` | v3 + ทริคของ Gemini/Neon (`README_v4_neon.md`) |
| `v5` | v4 + `light_fix` แก้แสงสีทั้งภาพ |
| `v5b` | ตัดสินทั้งภาพเดิมและภาพแก้แสง |
| `v6c` | v6 ของ Neon (แก้แสงทีละบริเวณ) + แก้บั๊กสลับการ์ด |
| `v8` | Neon `v8_shield` (ปิดรู NG→OK ของ v7) |
| `v8c` | v8 + คอมเมนต์ + `NO BOARD FOUND` |

v7 (Astra) อยู่ที่ `04_ai_agents/astra_v7/candidates/v7_astra_n/` · v6 ต้นฉบับอยู่ที่ `04_ai_agents/neon_gemini_v6_v8/candidates/v6_neon/`
v0 (โค้ดตัวอย่างของผู้จัด) ไม่ได้ใส่ เพราะเป็นไฟล์ของผู้จัด
