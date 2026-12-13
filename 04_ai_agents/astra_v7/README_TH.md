# astra/ : ที่ทดลองของ Astra 6.3 (รอบชิง 12 ธ.ค.)

Claude เตรียมไว้ **แต่ไม่ได้รัน Astra** ให้ Master T เป็นคนสั่งเอง · ตัวที่ได้จะชื่อ **v7**

## เริ่มยังไง
1. Astra ต้องเห็นทั้งโฟลเดอร์ `final_kit_2/` เพราะเครื่องมือเรียกใช้ `../round2_work`, `../round2_official`, `../visa` และต้องอ่าน `../neon/` (ของ Gemini) กับ `../READY.md`
2. เปิด Astra ที่โฟลเดอร์ `final_kit_2/astra/` แล้วสั่งรอบแรก (ให้คิดอย่างเดียว ยังไม่ทดลอง):
   > Read ASTRA.md fully, then everything it lists under "Read first" (our results up to v5b and Gemini's IDEAS.md). Do Phase A only: write IDEAS.md and PLAN.md in your own lane, not repeating Gemini. Do not use the GPU. Stop and tell me in Thai when both files are ready.
3. พอจะให้ทดลอง สั่งว่า
   > go. Run PLAN.md (Phase B, wrap GPU commands in gpulock.py astra), then Phase C. Write CANDIDATE_READY.md when v7 passes the gates.

## ทำไมไม่ซ้ำกับ Gemini
Gemini กำลังทำให้ตัวตรวจ OpenCV ที่มีอยู่ทนแสง (relight golden board, แก้แสงเฉพาะจุด, กันแสงสะท้อน, หาบอร์ดโดยไม่ใช้สีน้ำเงิน, โหวตต่อเนื่อง)
ใน ASTRA.md จึงสรุปงานของ Gemini ไว้ แล้วให้ Astra ไปอีกทาง:
1. ใช้ OWLv2 เองเป็นพยานคนที่สอง (เพิ่มหัวข้อชิ้นส่วนใน prompts.txt เช่น IC, micro USB) ซึ่งแอปผู้จัดรองรับ
2. สร้างตัวจำลองไฟโจมตีของตัวเองจากฟิสิกส์ที่วัดได้จากรูปจริง แล้วใช้ทดสอบทั้ง v5, v5b และ candidate ของ Gemini
3. ออกกฎตัดสินแยกตามโหมด ถ่ายทีละภาพ กับ ต่อเนื่อง ตามวิธีให้คะแนนจริง
4. รูปจริง 2 รูปที่ยังไม่มีใครแก้ได้ (ไฟน้ำเงินจนหาบอร์ดไม่เจอ, มือบังการ์ด)
5. เรื่องนำเสนอ (คะแนนความคิดสร้างสรรค์ 40)

## มีอะไรในโฟลเดอร์
| ไฟล์ | คืออะไร |
|---|---|
| `ASTRA.md` | โจทย์สำหรับ Astra: กติกา ผลถึง v5b สรุปงาน Gemini ทางของ Astra วิธีทำงาน เกณฑ์ผ่าน |
| `entry/` | ตัวส่งตอนนี้ = v5 |
| `ref_v5b/` | v5b (ตัดสินทั้งภาพดิบและภาพแก้แสง) |
| รูปจริง | ตารางใน ASTRA.md ข้อ 4: `Downloads/slop/` (25), `slop/ไฟ/` (หลอดไฟ 6), `../real_photos/organizer_cards/` (การ์ดผู้จัด 2 รูป), คลิป `Downloads/818741719.929681.mp4` |
| `tools/` | `fx.py` ตัวจำลอง, `stress.py` รันแบบแอปจริง, `sample.py` เซฟภาพจำลอง (ชุดเดียวกับของ Gemini) |
| `candidates/` `scratch/` | ที่ทำงานของ Astra |

## พอ Astra บอกว่ามี v7
บอก Claude ได้เลย Claude จะรันซ้ำเองบน VisA test, รูปจริง 25 รูป และกล้องจริง แล้วเทียบกับ v5, v5b และ candidate ของ Gemini ในตารางเดียว
