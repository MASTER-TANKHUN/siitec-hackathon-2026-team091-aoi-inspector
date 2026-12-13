# 04_ai_agents: งานของ AI agent ที่ทีมสั่งให้ทดลองคู่ขนาน

ทีมใช้ Claude เป็นหลัก (สร้าง v3, เครื่องมือวัดผล, ตรวจซ้ำทุกตัวเลข) และให้ agent อื่นหาจุดอ่อน/เสนอรุ่นใหม่ ทุกรุ่นที่ agent เสนอถูกรันซ้ำก่อนเลือก (ดู `05_results/notes/READY.md`)

| โฟลเดอร์ | agent | ผลงาน |
|---|---|---|
| `round2_gemini_v4/` | Gemini (Neon) | v4: หาบอร์ดหลายสมมติฐาน, white balance จากขอบกระดาษ, ดึงภาพเอียง, โหวต · `REPORT.md`, `IDEAS.md` |
| `neon_gemini_v6_v8/` | Gemini (Neon) | v6 (แก้แสงทีละบริเวณ) และ **v8_shield** (ฐานของตัวส่ง) · `GEMINI.md`, `REPORT.md`, `v8_brief/` (โจทย์ที่ Claude ส่งให้แก้ + log ที่ Claude รันซ้ำ) |
| `astra_v7/` | Astra | v7: ตรวจชิ้นส่วนด้วยกฎแยกโหมด · `ASTRA.md` (prompt), `REPORT.md` |
| `Gemini_Extra_Lead/` | Gemini | คู่มือเอาตัวรอดหน้างาน, pitch, ถาม-ตอบ |

ไม่ได้ใส่: `scratch/` ของทุก agent (แคชภาพ + กรอบ OWLv2 รวม ~1.8 GB)
