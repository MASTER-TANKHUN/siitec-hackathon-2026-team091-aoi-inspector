# neon/ : ที่ทดลองของ Gemini (รอบชิง 12 ธ.ค.)

Claude เตรียมไว้ **แต่ไม่ได้รัน Gemini** ให้ Master T เป็นคนสั่งเอง

## เริ่มยังไง
1. Gemini ต้องเห็นทั้งโฟลเดอร์ `final_kit_2/` เพราะเครื่องมือเรียกใช้ `../round2_work`, `../round2_official` และ `../visa`
   - เครื่องนี้ยังไม่มี Gemini CLI ถ้าใช้เครื่องอื่น ให้คัดลอกทั้ง `final_kit_2/` ไป (ใหญ่ราว 950 MB ส่วนใหญ่เป็น `visa/`)
   - ต้องมี Python + torch + transformers + opencv แบบเดียวกับเครื่องนี้
2. เปิด terminal ที่โฟลเดอร์ `final_kit_2/neon/` แล้วพิมพ์ `gemini` (Gemini CLI อ่าน `GEMINI.md` ในโฟลเดอร์นี้เอง)
3. พิมพ์สั่งว่า
   > Read GEMINI.md fully. Start with Phase A: think and research hard, write IDEAS.md (25+ ideas, ranked). Then one big shot, then candidates. Tell me when CANDIDATE_READY.md exists.
4. ถ้ารันบนโน้ตบุ๊กแข่งเครื่องนี้ ให้ Gemini ห่อคำสั่งที่ใช้ GPU ด้วย `gpulock.py` (เขียนไว้ใน GEMINI.md แล้ว) จะได้ไม่แย่ง Intel Arc กับ Claude หรือกับแอปตอนซ้อม

## มีอะไรในโฟลเดอร์
| ไฟล์ | คืออะไร |
|---|---|
| `GEMINI.md` | โจทย์สำหรับ Gemini: กติกา ผลวันนี้ จุดอ่อน วิธีทำงาน (คิด → big shot → candidate) เกณฑ์ผ่าน |
| `entry/` | จุดเริ่ม = v5 (v4 + แก้แสงสี) |
| `tools/fx.py` | ตัวจำลองการโจมตี: โต๊ะขาว แสงสะท้อน เงา แสงสี (ปานกลาง/จัด) |
| `tools/stress.py` | รันแบบแอปจริงภายใต้การโจมตี บอกผลแยกตามสี และนับบอร์ดเสียที่หลุดเป็น OK |
| `tools/sample.py` | บันทึกภาพจำลองไว้ดู |
| `candidates/` `scratch/` | ที่ทำงานของ Gemini |

## พอ Gemini บอกว่ามี candidate
บอก Claude ได้เลย Claude จะรันซ้ำเองบน VisA test (Gemini ไม่ได้รัน) ชุดภาพจำลองทั้งหมด และกล้องจริง ก่อนเสนอให้ทีมใช้
