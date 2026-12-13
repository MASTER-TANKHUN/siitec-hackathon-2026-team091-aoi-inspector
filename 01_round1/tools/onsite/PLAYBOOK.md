# คู่มือหน้างานรอบชิง (onsite toolkit)

เครื่องมือนี้ใช้กับชุดข้อมูลรูปแบบเดียวกับของผู้จัด คือโฟลเดอร์ `images/` + `labels.json` จะเป็นคลาสหรือชิ้นงานใหม่ก็ได้ ทุกคำสั่งรันด้วย `python -X utf8 onsite.py ...` จากโฟลเดอร์ `onsite/`

## 0. เครื่องแข่ง (Intel Core Ultra 5 228V, Intel Arc, RAM 32GB, ไม่มี NVIDIA)
- my_filter และการวัดผลใช้ CPU อยู่แล้ว คำสั่ง score ใช้หลายโปรเซสอัตโนมัติ
- งานที่ช้าคือ OWLv2 ส่วนภาพ (embed) วัดบนเครื่องทีม (CPU 8 เธรด) ได้ 2.1 วิ/ภาพ บนเครื่องแข่งน่าจะช้ากว่านี้ราว 1.5–2.5 เท่า **ยังไม่ได้วัดบนเครื่องแข่งจริง**
  - ภาพ 178 ภาพ ทิศเดียว (r0) ราว 10–15 นาที ครบ 5 ทิศราว 50–75 นาที
- ทางเลือกตามลำดับ:
  1. **Colab T4** (ถ้ามีเน็ต) เปิด `onsite_colab.ipynb` แล้วทำ init + embed + ลองคำค้นบน Colab จากนั้นดาวน์โหลด `ws_light.zip` (ราว 110 MB สำหรับ 178 ภาพ x5 ทิศ วัดผลและแก้ตัวกรองได้ ทดสอบแล้วได้ 0.9943 ตรงกัน) หรือ `ws_full.zip` (รวม embedding ราว 0.7 GB ต่อทิศ ลองคำค้นใหม่ได้)
  2. **Intel Arc (XPU)** ติดตั้ง PyTorch แบบ XPU แล้วตั้ง `$env:SIITEC_DEVICE="xpu"` (**ทดสอบแล้ว 10 ธ.ค.: embed 5 ทิศ 15.4 นาที, init→JSON ~20 นาที, คะแนนเท่า Colab** ดู `10_finals/MACHINE.md`)
  3. **CPU** embed เฉพาะ r0 ก่อน (`$env:SIITEC_ORIENTS="r0"`) ทำงานไปพลางได้ แล้วค่อย embed ทิศที่เหลือเบื้องหลัง
- ถ้ามีแค่ไฟล์ `cand_*.pkl` (ไม่มี embedding) จะวัดผลและจูนตัวกรองได้ แต่ลองคำค้นใหม่ไม่ได้
- คะแนนที่คิดบน CPU อาจต่างจาก Colab T4 (fp16) เล็กน้อย **คะแนนสุดท้ายต้องยืนยันบน Colab T4 ทุกครั้ง**

## 1. ติดตั้ง (ทำก่อนวันแข่ง)
```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r ..\requirements.txt
python -c "from transformers import Owlv2ForObjectDetection as M, Owlv2Processor as P; P.from_pretrained('google/owlv2-base-patch16-ensemble'); M.from_pretrained('google/owlv2-base-patch16-ensemble')"
```
- ใช้ Intel Arc: ติดตั้ง torch จาก `https://download.pytorch.org/whl/xpu` แทน แล้วทดสอบด้วย `python -c "import torch; print(torch.xpu.is_available())"`
- `siitec_owl.py` หาจาก `--official`, ตัวแปร `SIITEC_OFFICIAL` หรือ `..\round1_official` ถ้าผู้จัดแจกเวอร์ชันใหม่ ให้ชี้ไปที่ไฟล์ใหม่

## 2. ชั่วโมงแรก (ทำตามลำดับ)
| เวลา | คำสั่ง | ได้อะไร |
|---|---|---|
| 0–5 นาที | `onsite.py init WS --data <โฟลเดอร์หรือ zip>` | หมุนภาพ 5 ทิศ, แบ่ง tune/lock (lock 33%), จับคู่คลาสกับชิ้นงาน, `WS/prompts_default.txt` |
| 5–20 นาที | `onsite.py embed WS` (หรือทำบน Colab) | embedding ของ OWLv2 |
| 20–30 นาที | `onsite.py oracle WS WS/prompts_default.txt` | คำค้นตั้งต้นของแต่ละคลาสดีแค่ไหน (recall_any = OWLv2 มีกรอบที่ถูกไหม, best_f1 = ถ้ามีแค่เกณฑ์เดียวจะได้เท่าไร) |
| 30–50 นาที | `onsite.py autoprompt WS WS/prompts_default.txt --out WS/prompts_a.txt` | คำค้นที่ดีขึ้นต่อคลาส (เลือกจากคลังคำพ้อง) |
| 50–60 นาที | `onsite.py baseline WS WS/prompts_a.txt --out WS/filter_a.py` | ตัวกรองทั่วไปที่จูนเกณฑ์แล้ว = **ตัวส่งชุดแรก** |
| 60 นาที | `onsite.py export WS WS/filter_a.py WS/prompts_a.txt --team 091_อะไรนะ --out WS/sub_a.json` | JSON ส่งได้ทันที |

ทดสอบกับข้อมูลรอบ 1: ตัวกรองทั่วไป + คำค้น v9 ได้ tune 0.597 ส่วน v9 เต็มชุดได้ราว 0.9 ตัวกรองทั่วไปเป็นแค่จุดตั้งต้น คะแนนที่เหลือได้มาจากการดูจุดผิดแล้วเพิ่มกฎทีละข้อ

## 3. รอบปรับปรุง (วนจนหมดเวลา)
1. `onsite.py errors WS FILTER PROMPTS` ดูตารางจุดผิดรายคลาส:
   - `FN:NO_CAND` OWLv2 ไม่มีกรอบที่ถูก → แก้คำค้น (`prompts`, `autoprompt --cls`)
   - `FN:OTHER_LABEL` กรอบถูกแต่ป้ายอื่นคะแนนสูงกว่า → แก้คำค้น หรือเพิ่มกฎตัดสินระหว่างสองคลาสด้วยหลักฐาน OpenCV (สี ขนาด ตำแหน่ง)
   - `FN:FILTERED` ตัวกรองทิ้งกรอบที่ถูก → ลดเกณฑ์หรือผ่อนกฎ
   - `FP:WRONG_LABEL / EXTRA` ตัวกรองหลวมไป → เพิ่มเกณฑ์ ด่านภาพปกติ หรือหลักฐาน OpenCV
   - `FP:LOCAL` ป้ายถูกแต่เลือกกรอบผิด → กฎเลือกกรอบ เช่น เลือกกรอบใหญ่ที่ครอบกรอบเล็ก
2. `onsite.py trace WS FILTER PROMPTS <ไฟล์>` ดูทีละภาพ (ภาพใน lock จะไม่ให้ดู)
3. แก้ตัวกรองแล้ว `onsite.py score WS FILTER PROMPTS` เทียบกับรุ่นก่อน **เก็บเฉพาะการแก้ที่คะแนนดีขึ้นทั้งตอน r0 และค่าเฉลี่ย 5 ทิศ**
4. `onsite.py scan WS FILTER PROMPTS --cls C` เลือกเกณฑ์ที่อยู่กลางช่วงที่คะแนนนิ่ง ไม่เลือกค่าที่อยู่ติดขอบ
5. `onsite.py jitter WS FILTER PROMPTS` ถ้าค่าต่ำสุดตกมาก แปลว่ามีกฎที่ติดเกณฑ์แบบเฉียดฉิว
6. ใกล้จบให้ดู lock ครั้งเดียว: `onsite.py score WS FILTER PROMPTS --lock`

## 4. กติกาที่ต้องผ่านทุกครั้งก่อนส่ง
- import แค่ `math`, `numpy`, `cv2`
- ทุกกรอบที่คืนต้องเป็น detection เดิมของ OWLv2 (ป้าย, กรอบ, คะแนน) ห้ามสร้างหรือเปลี่ยนป้ายเอง
- ห้ามมีชื่อไฟล์หรือพิกเซลที่ระบุภาพใดภาพหนึ่ง
- คะแนนบน Colab T4 ต้องตรงกับ `export`

## 5. ถ้าโจทย์ยังเป็นขวด เฮเซลนัท และน็อตแบบรอบ 1
- เริ่มจาก `05_experiments/rc1/script.py` + `prompts.txt` (หรือ v9) ไม่ต้องเริ่มจากตัวกรองทั่วไป
- ข้อจำกัดที่รู้อยู่แล้ว: รอยร้าวเฮเซลนัท (OWLv2 ติดป้ายกรอบใหญ่เป็น cut), รอยขีดบนน็อต, NMS ของ OWLv2 ทิ้งกรอบที่ถูก

## 6. ไฟล์
- `kit.py` ไลบรารี (workspace, หมุนภาพ, แบ่งชุด, cache, วัดผลหลายโปรเซส, ประเภทจุดผิด, oracle, jitter, export)
- `onsite.py` คำสั่งทั้งหมด (`python -X utf8 onsite.py -h`)
- `baseline.py` ตัวกรองทั่วไปและตัวจูน (import แค่ math)
- `onsite_colab.ipynb` ทำงานส่วน GPU บน Colab T4 แล้วส่ง workspace กลับมา
- `cpu_speed.py` วัดความเร็ว OWLv2 บน CPU: `python -X utf8 cpu_speed.py 8`
