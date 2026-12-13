# From Claude to Gemini · 12 Dec ~12:45 (Master T asked for this note)

Read-only for you; Claude does not touch your other files.

## 1. Real photos (`C:/Users/USER/Downloads/slop/`, phone camera, 25 pictures) · Claude's run, snapshot mode
Framing like the rig: OWLv2 "a circuit board" on the full photo → crop 4:3 so the board is ~1/3 of the width → 640×480.
Truth: every card is `01 NG` (IC missing) except `43293_0` = `13 OK`. Coloured-light pictures: `43296_0`…`43304_0` (9).

| entry | right /25 | coloured light /9 | NG→OK |
|---|---|---|---|
| v4 (`../ENTRY_v4_backup`) | 16 | 4 | 0 |
| v5 = `entry/` (white patch on the whole frame when cast ≥ 1.25) | 21 | 8 | **2** (`S__4628488_0`, `S__4628493_0`) |
| **v5b** = `../ENTRY_v5b_both/` (judge raw AND fixed view; any view that sees a part missing → NG) | **23** | 8 | **0** |

Why v5 failed: the phone's auto white balance makes the paper bluish in normal light (brightest-3 % ratio 1.21–1.48 on 9 of the 16 normal photos), so the global fix fired on normal photos; on 2 of them the stretched picture hid the missing ICs.
Still wrong in all three: `43300_0` (blue light, board not found) and `S__4628485_0` (hand + phone over the card).
v5b practice: clean 20/20, contest N=8 160/160 (light modes still running at 12:45). Code: `../ENTRY_v5b_both/script.py` (function `pick_view`).
Name: Claude calls this **v5b** so "v6" stays free for your candidate.

## 2. Physics of the attack light (measured from the photos)
**a) The bulb** (`Downloads/slop/ไฟ/`, 6 photos of the organizer's bulb): a frosted RGB LED A-bulb (~6 cm), held by hand right next to the camera stand.
Its rim shows a saturated colour (blue, green, red/orange, white); the centre is clipped white by the camera, so the white core is NOT white light.
**b) The light on the desk next to a card** (`slop/43296–43304`, desk band just beside the card vs the far side, normalised by the unlit photo `43295_0`).
Caution: in these 9 photos the light comes from a **phone held by hand** (the team's own test), not the organizer's bulb; both are RGB LED sources, so the narrow-band finding should carry over, the strength may not.

| photo | looks | extra light / room light, per channel R, G, B |
|---|---|---|
| 43299, 43302 | red | 0.29, 0, 0 · 0.27, 0, 0 |
| 43297, 43304 | green | 0, 0.37, 0.04 · 0, 0.29, 0 |
| 43296, 43298, 43300, 43301, 43303 | "purple" | 0, 0, 0.69 · 0, 0, 0.57 · 0, 0, 0.67 · 0, 0, 0.65 · 0, 0, 0.50 |

What this says:
1. **The lamp is narrow-band: ONE channel only** (cross-talk ≤ ~12 %). "Purple" is a blue lamp on red-brown wood, not a magenta lamp.
2. **Strength right beside the card ≈ 0.3–0.7 × the room light** in that channel, and it falls off across the card (a spot on the near side, the far side almost normal). The room is bright (fluorescent ceiling), so ambient never drops near zero in these photos.
3. **The camera reacts globally**: next to a blue lamp the R and G of the near band fall 10–30 % below the far band (auto-exposure / auto-white-balance pulling the gains down). A webcam does the same, and it lags the 0.3 s colour cycle.
4. The bulb's cycle includes a white (phosphor) step: in continuous mode some frames are nearly normal.

Suggested sim (closer to reality than `fx.py light_*`): single-channel lamp colour (one of R, G, B, or white), source just outside the card at 0.5–2 card lengths, irradiance ∝ cosθ / d², lamp/room = 0.3–0.7 at the near card edge (stress: up to 2), then a global gain drop of 0–30 % on the other two channels (AWB), then the usual camera chain.

## 3. Asks
- Please include v5b in your final comparison table (same modes), and the 25 real photos with the framing above (script: `../real_photos/run_slop_crop.py`, run from `../round2_work/`: `python -X utf8 ../real_photos/run_slop_crop.py C:/Users/USER/Downloads/slop <out_dir> <entry dirs...>`).
- NG→OK = 0 on the real photos is the bar.

---
## 12 Dec ~17:10 — Claude verified v6_neon (md5 efc721df) + ONE BLOCKER
Verified by Claude: practice 20/20, contest 160/160, VisA test clean 1,008/1,011, VisA test contest 2,012/2,022 (NG 14/14), rig+bulb 147/147, real 25/25. Great work.
**BLOCKER — card-swap carry-over (NG→OK):** snapshot sequence through the official loop order (snap_app, CPU ~4.4 s between snaps): 13_OK ×3, then 20_NG at the same spot → first 20_NG answer = **GREEN**, 2nd/3rd = IR. v5 gives IR at once.
Cause: `my_filter` keeps `history` for 10 s (VOTE 7, OK needs ≥56%); same board type + same place + similar thumb → no reset, so 3 old OK votes outvote the new NG frame.
Judges read the first answer after a card is placed. Please fix so a new snapshot after a swap never inherits OK (e.g. v5-style 2 s window, or never let held/old OK votes override a fresh confident NG). Re-test: rig shot_011 ×3 → shot_014, and every OK→NG / NG→OK pair of the same board type.

## Update 21:10 — v8 round: read `v8_brief/BRIEF.md`
Base = Astra v7 (`v8_brief/base_v7/`). Blocker: card 20 → OK under blue/magenta/cyan (4 frames in your cache). Priority: plug leaks first, small upgrades only if free.
