# hw: กล้อง → AI → ตรวจคำตอบ → Arduino servo (+ log + ตารางทดสอบ)

ทำตาม Finalist Playbook ของ PorTCAS: แยกเป็นขั้น รับภาพ → โมเดล → ตัวตรวจคำตอบ → คำสั่ง → อุปกรณ์ ทุกขั้นจับเวลาและบันทึกลง CSV ถ้าพลาดจะรู้ว่าพลาดที่ขั้นไหน

| ไฟล์ | หน้าที่ |
|---|---|
| `protocol.py` | รูปแบบข้อความระหว่างโน้ตบุ๊กกับบอร์ด (เลขลำดับ + checksum) |
| `decision.py` | ตัวตรวจคำตอบ: ทุกผลลัพธ์ของโมเดลต้องกลายเป็น PASS / REJECT / REVIEW อย่างใดอย่างหนึ่ง ถ้าคำตอบผิดรูปแบบหรือโมเดลพัง → REVIEW ไม่ปล่อยผ่าน |
| `device.py` | ส่งคำสั่งทีละคำสั่งแบบไม่ใช้ thread มี timeout และ retry (ส่งเลขลำดับเดิมซ้ำ บอร์ดไม่ขยับซ้ำ) และมี `SimLink` บอร์ดจำลองที่ทำงานตามกฎเดียวกับเฟิร์มแวร์ |
| `pipeline.py` | ทางเดินหลัก รับภาพจากโฟลเดอร์หรือกล้อง เขียน CSV หนึ่งแถวต่อชิ้นงาน |
| `owl_model.py` | OWLv2 + my_filter ของเราในรูปโมเดลของ pipeline |
| `perturb.py` | สร้างภาพกรณียาก: มืด, สว่าง, คอนทราสต์ต่ำ, เบลอ, เอียง 15°, ภาพไม่ครบ, เงาบัง, ของรก |
| `testtable.py` | ตารางทดสอบแยกตามสภาพ: ถูก / REVIEW / ปล่อยของเสียผ่าน / คัดของดีทิ้ง / บอร์ดทำตามคำสั่ง / เวลา p50 และ p95 พร้อมกราฟ |
| `firmware/sorter_v2/sorter_v2.ino` | เฟิร์มแวร์ UNO/Nano |
| `tests/` | เทสต์ 54 ข้อ: `python -m pytest -q hw/tests` |

## คำสั่ง (รันจากโฟลเดอร์แม่ของ `hw/`)
```powershell
python -X utf8 -m hw.perturb ภาพต้นฉบับ ภาพทดสอบ
python -X utf8 -m hw.pipeline folder ภาพทดสอบ --model owl --prompts P.txt --script S.py --category bottle --device sim --reject 0 --review 0 --log logs\run1.csv
python -X utf8 -m hw.testtable logs\run1.csv --out logs\table.md --png logs\table.png
python -X utf8 -m hw.pipeline camera 0 --model owl --prompts P.txt --script S.py --category bottle --device COM3 --condition lamp_on
```
- `--device sim` ใช้บอร์ดจำลอง, `none` ไม่ส่งคำสั่ง, `COM3` บอร์ดจริง (หาพอร์ตด้วย `python -m serial.tools.list_ports`)
- `--model fake` ไม่ใช้ AI (ภาพมืด = ตำหนิ) ใช้ทดสอบทางเดินอย่างเดียว
- **เกณฑ์:** ถ้าใช้ my_filter ของเราซึ่งเลือกกรอบมาแล้ว ให้ใช้ `--reject 0 --review 0` (มีกรอบผ่าน = REJECT) ส่วน `--reject 0.3 --review 0.1` ใช้กับคะแนนดิบของ OWLv2 ต้องเลือกเกณฑ์จากตารางทดสอบ
- กล้อง: กด `g` = ชิ้นดี, `d` = มีตำหนิ, เว้นวรรค = ไม่ระบุ, `q` = ออก ภาพที่กดจะเก็บไว้ใน `captures/`

## โปรโตคอล (115200 baud)
```
โน้ตบุ๊ก → บอร์ด   <seq>:<CMD>[:<arg>]*<CS>      เช่น 7:REJECT*3A   CS = XOR ทุกตัวอักษรก่อน '*' (hex 2 หลัก)
บอร์ด → โน้ตบุ๊ก   ACK:<seq>:<info>*<CS> | NAK:<seq>:<BADCS|BADCMD|BADARG|BUSY|OVERFLOW>*<CS> | READY:sorter-v2*<CS> | EVT:WATCHDOG*<CS>
คำสั่ง: PING PASS REJECT REVIEW HOME STATUS ANGLE:<0-180>
```
- PASS/REJECT/REVIEW: servo ไปมุมที่ตั้งไว้ ค้าง 600 ms แล้วกลับ 90° ระหว่างนั้นถ้ามีคำสั่งขยับใหม่จะตอบ BUSY (โน้ตบุ๊กส่งซ้ำเอง)
- เลขลำดับซ้ำ (เช่นตอน ACK หายแล้วส่งใหม่): บอร์ดตอบคำตอบเดิม แต่ไม่ขยับซ้ำ
- ไม่มีคำสั่งถูกต้องเข้ามา 5 วินาทีระหว่างที่ servo ไม่อยู่ท่าเริ่มต้น: กลับ 90° และส่ง EVT:WATCHDOG
- watchdog ของ AVR ตั้งไว้ 1 วินาที ถ้าโปรแกรมค้างบอร์ดจะรีเซ็ตเอง
- มุมปรับได้ที่ต้นไฟล์ `.ino` และต้องแก้ใน `SimBoard` ให้ตรงกัน

## อะไรยืนยันแล้ว อะไรยัง
- ✅ เทสต์ 54 ข้อผ่าน: โปรโตคอลสุ่ม 2,000 กรอบ, ตรวจจับอักษรเสียทีละตัว, ตัวตรวจคำตอบไม่เคยปล่อย PASS เมื่อข้อมูลผิดรูปแบบ (สุ่ม 3,000 ครั้ง), ACK หาย / checksum เสีย / BUSY / บอร์ดตาย / เลขลำดับวนรอบ, watchdog
- ✅ คอมไพล์เฟิร์มแวร์ด้วย arduino-cli สำหรับ `arduino:avr:uno` ผ่านโดยไม่มีคำเตือน (flash 21%, RAM 24%)
- ✅ ทดสอบครบวงจรด้วย OWLv2 + rc1 + บอร์ดจำลอง บนภาพขวด 8 ภาพ × 9 สภาพ
- ❌ **ยังไม่เคยต่อบอร์ดจริง** พฤติกรรมของเฟิร์มแวร์ยืนยันได้แค่ว่า `SimBoard` เขียนตามกฎเดียวกัน ต้องทดสอบด้วย `PING`, `ANGLE:0/180`, ถอดสาย USB ระหว่างทำงาน และส่งคำสั่งเสีย
- ❌ ยังไม่ได้ลองกล้องจริงบนโน้ตบุ๊กแข่ง
