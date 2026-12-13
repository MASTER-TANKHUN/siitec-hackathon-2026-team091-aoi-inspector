# PLAYBOOK รอบชิง (12–13 ธ.ค. 2569): เห็นโจทย์แล้วทำอะไรก่อน

## 0. 30 นาทีแรก (ทุกคนทำพร้อมกัน ยังไม่เขียนโค้ด)
1. **อ่านโจทย์และเกณฑ์ให้คะแนน** แล้วจดลง `10_finals/RULES_FINAL.md`:
   - ใช้โมเดลอะไรได้บ้าง (OWLv2 อย่างเดียว? VLM อื่นได้? API ได้?) import อะไรได้ เทรนได้ไหม
   - ส่งอะไร (JSON / โค้ด / วิดีโอ / ต้นแบบจริง) วัดผลอย่างไร บนเครื่องไหน (Colab T4?)
   - มีฮาร์ดแวร์ไหม (กล้อง Arduino servo) ต้องนำเสนอกี่นาที
   - **ถามทีมงานทันทีถ้าไม่ชัด** (รอบ 1 เคยเสียงานทั้งหมดเพราะ OpenCV ตีกรอบเองแล้วผิดกติกา)
2. **เขียนประโยคเดียว:** "ระบบช่วย ___ ตัดสินใจเรื่อง ___ และพิสูจน์ว่าดีขึ้นด้วย ___"
3. **เลือกเส้นทาง** จากตารางข้อ 1 แล้วแบ่งคนตามข้อ 3

## 1. เลือกเส้นทางตามรูปแบบโจทย์
| โจทย์เป็นแบบ | เริ่มที่ | ได้ผลแรกภายใน |
|---|---|---|
| **A. OWLv2 + my_filter แบบรอบ 1 แต่ข้อมูล/คลาสใหม่** | `onsite/` ตาม `onsite/PLAYBOOK.md` ข้อ 2 (init → embed → oracle → autoprompt → baseline → export) | ~1 ชม. (JSON แรก) |
| **A'. ชิ้นงานเดิม (ขวด เฮเซลนัท น็อต)** | `05_experiments/rc1/` หรือ v9 ไม่ต้องเริ่มจากศูนย์ (ดู KNOWLEDGE ข้อ 7 ว่าเลือกตัวไหน) | ทันที |
| **B. กล้อง/ชิ้นงานจริง → ตัดสิน → Arduino servo** | `hw/` (`hw.pipeline` + `--device sim` ก่อน แล้วค่อยต่อบอร์ดจริง) | ~1 ชม. (ทางเดินหลักครบด้วย sim) |
| **C. ตอบคำถาม / อธิบายเป็นภาษา (VLM)** | `99_extras_pre_round1/practice/vlm_qa.py` (Qwen3-VL-2B) + `hw/decision.decide_text` เป็นตัวกลาง | ~1 ชม. |
| **D. คัดแยกชนิด / นับจำนวน / ชิ้นส่วนหาย** | OWLv2 คำค้นชนิดชิ้นงาน + นับกรอบ (`_handoff.md` หัวข้อ "แนวโจทย์ที่อาจเจอ") ต่อเข้า `hw/` | ~1–2 ชม. |
| **E. ไม่ตรงแบบไหนเลย** | ทางเดินหลักตาม `WORKFLOW.md` ข้อ 1 ก่อน (รับข้อมูล → โมเดล → ตรวจคำตอบ → ผลลัพธ์) แล้วค่อยเพิ่มความฉลาด | – |

## 2. เส้นทาง A แบบละเอียด (ถ้าเป็น OWLv2 + filter)
```powershell
cd "D:\siit hack\onsite"
python -X utf8 onsite.py init ..\11_finals_work\ws --data <โฟลเดอร์หรือ zip ของผู้จัด>
# embed: เครื่องนี้ไม่มี NVIDIA → ทำบน Colab (onsite_colab.ipynb) แล้วโหลด ws_light.zip/ws_full.zip กลับมา หรือ CPU/XPU ดู 10_finals/MACHINE.md
python -X utf8 onsite.py embed ..\11_finals_work\ws
python -X utf8 onsite.py oracle ..\11_finals_work\ws ..\11_finals_work\ws\prompts_default.txt
python -X utf8 onsite.py autoprompt ..\11_finals_work\ws ..\11_finals_work\ws\prompts_default.txt --out ..\11_finals_work\ws\prompts_a.txt
python -X utf8 onsite.py baseline ..\11_finals_work\ws ..\11_finals_work\ws\prompts_a.txt --out ..\11_finals_work\ws\filter_a.py
python -X utf8 onsite.py export ..\11_finals_work\ws ..\11_finals_work\ws\filter_a.py ..\11_finals_work\ws\prompts_a.txt --team 091_อะไรนะ --out ..\11_finals_work\ws\sub_a.json
```
**ส่ง sub_a.json ได้ทันที (ตัวสำรอง)** แล้วจึงเริ่มปรับปรุง:
1. คัดลอก `10_finals/templates/filter_template.py` → `11_finals_work/script_dev.py` ใส่ THRESHOLD/SIZE_BOUNDS จาก `filter_a.py`
2. `onsite.py errors` ดูว่าพลาดเพราะอะไร → เลือกฟังก์ชันใน `toolkit/cvlib.py` ตามลักษณะชิ้นงาน:
   | ชิ้นงาน/ตำหนิ | ฟังก์ชัน |
   |---|---|
   | สมมาตรเมื่อหมุน (น็อต เฟือง ใบพัด) | `rotational_asymmetry` (เปลี่ยน `angles` ตามจำนวนแฉก) |
   | กลม (ขวด ฝา แหวน จาน) | `angular_anomaly`, `tangential_energy`, `angular_hot_bins` |
   | ผิวธรรมชาติ ลายไม่สม่ำเสมอ (ถั่ว ผลไม้ ไม้) | `local_contrast` |
   | สีเปื้อน หมึก สนิม | `chroma_deviation`, `white_mask` |
   | รอยร้าว ร่องยาว | `frangi_dark_valley` + `skeleton_longest` |
   | รู หลุม จุดมืดเล็ก | `dark_blobs_fullres` (ความละเอียดเต็ม) |
   | ภาพปกติถูกทักผิด (FP) | `normal_gate` |
   | ป้ายถูกแต่เลือกกรอบผิด | `hot_roi` / `component_rois` + `select_box_by_evidence` |
3. `python -X utf8 10_finals/toolkit/bundle.py script_dev.py script.py` (รวม cvlib + ตรวจกติกา) → `onsite.py score` → รับหรือไม่รับตามเกณฑ์ใน `templates/LOG.md`
4. ใกล้จบ: `onsite.py jitter`, ดู lock ครั้งเดียว, export, **ยืนยันคะแนนบน Colab T4** แล้วค่อยส่ง

## 3. แบ่งคน (ตกลงตั้งแต่ชั่วโมงแรก ว่าข้อมูลเข้า-ออกหน้าตาแบบไหน)
| บทบาท | ทำอะไร | เครื่องมือ |
|---|---|---|
| ภาพและโมเดล | คำค้น, ตัวกรอง, วัดคะแนน | `onsite/`, `cvlib`, Colab |
| ตรรกะและอุปกรณ์ | แปลงผลเป็นคำสั่ง, Arduino, กรณีผิดพลาด | `hw/`, `hw/firmware/` |
| รวมระบบและหลักฐาน | ตารางทดสอบ, กราฟ, สไลด์, ซ้อมพูด | `hw.testtable`, `practice/evidence.py`, `08_presentation/` |
ใช้ Claude หลาย session ได้: session ละงาน ห้ามสองคนแก้ไฟล์เดียวกัน

## 4. แผนเวลา 2 วัน (ปรับตามเวลาจริงที่ประกาศ)
| ช่วง | เป้าหมาย | ต้องมีก่อนผ่านช่วงนี้ |
|---|---|---|
| วัน 1 ชม. 0–1 | อ่านกติกา, ประโยคเดียว, เลือกเส้นทาง, แบ่ง tune/lock | `RULES_FINAL.md` + workspace |
| วัน 1 ชม. 1–3 | **ทางเดินหลักครบ** (ผลแรกที่ส่งได้ / pipeline ครบด้วย sim) | ไฟล์ส่งสำรองชุดแรก |
| วัน 1 บ่าย–ค่ำ | ปรับปรุงทีละข้อตาม `errors` บันทึกลง LOG | คะแนน tune ดีขึ้นพร้อมเหตุผล |
| วัน 1 กลางคืน | งานยาวรันเบื้องหลัง (embed ทิศที่เหลือ, ทดสอบซ้ำ) คนนอน | – |
| วัน 2 เช้า | ทดสอบกรณียาก (`hw.perturb`), ตารางทดสอบ, ฮาร์ดแวร์จริง | ตารางทดสอบ + กราฟ |
| วัน 2 ก่อนส่ง 3 ชม. | **หยุดเพิ่มฟีเจอร์** ดู lock ครั้งเดียว, ยืนยัน Colab T4, export | ไฟล์ส่งจริง |
| วัน 2 ก่อนนำเสนอ | สไลด์ + ซ้อมตอบคำถาม (`MATH_BEHIND.md`, `08_presentation/`) | ซ้อมครบ 1 รอบ |

## 5. เล่างาน (โครงที่กรรมการชอบ จาก Finalist Playbook)
ปัญหาเดิม → วิธีที่ออกแบบ → สิ่งที่ทำงานได้ → **ผลทดสอบ (ตาราง)** → ข้อจำกัดและก้าวต่อไป
- ตัวเลขทุกตัวมาจากชุด lock / ตารางทดสอบ ไม่ใช่ความมั่นใจที่โมเดลพิมพ์เอง
- พูดตรง ๆ ว่าอะไรยังไม่ได้ทดสอบ และถ้าใช้ VLM ต้องบอกว่าทำไมวิธีง่ายกว่ายังไม่พอ

## 6. ถ้าเกิดปัญหา
| อาการ | ทำ |
|---|---|
| ไม่มีเน็ต / Colab ใช้ไม่ได้ | OWLv2 บน CPU/XPU ของเครื่องนี้ (โมเดลโหลดไว้แล้ว ดู MACHINE.md) embed เฉพาะ r0 ก่อน `$env:SIITEC_ORIENTS="r0"` |
| ไม่มีบอร์ด / บอร์ดพัง | `--device sim` + อัดจอ, หรือ Wokwi (`practice/servo_serial/`) |
| พอร์ต COM เปิดไม่ได้ | ปิด Serial Monitor, เปลี่ยนสาย USB (สายชาร์จอย่างเดียวส่งข้อมูลไม่ได้), ไดรเวอร์ CH340 |
| คะแนน Colab ไม่ตรงกับในเครื่อง | เช็ก T4 (ไม่ใช่ A100/CPU), batch ≠ 1, ไฟล์ JSON ตรงกับ script ล่าสุด |
| เวลาเหลือน้อย | ส่งตัวสำรองที่ยืนยันแล้ว อย่าส่งของที่ยังไม่ได้ตรวจ |
