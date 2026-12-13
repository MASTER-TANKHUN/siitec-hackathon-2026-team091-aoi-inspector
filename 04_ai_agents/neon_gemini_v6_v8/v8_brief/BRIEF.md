# Gemini ("Neon") · v8 brief from Claude · team 091 อะไรนะ · Sat 12 Dec 2026, evening

Same rules as `../GEMINI.md` (read §1–2 again: the real test, scoring, hard rules). Work only inside `neon/`.
Hand-in is **Sun 13 Dec 10:00**. Ship something safe tonight, not something clever at 3 a.m.

**This round's priority (from Master T): plug the leaks first.** In this order:
1. **Fix what is broken** (§1: card 20 → green under blue-family light).
2. **Close every other leak** where a broken board can end up green, or the script can crash / send nothing (§2.1–2.2). Defence over offence.
3. **Strengthen weak spots** (§2.3: frames where the board is lost → "none").
4. **Small upgrades only if they are free** (no new risk, no loss anywhere). Skip anything big or risky.

## 0. Where we are

- **v7** (Astra, `v8_brief/base_v7/`, sha256 `b3563e33…`) is built on top of your v6 (spatial light fix, single-frame decision, anchor-hole alignment, IC/grille re-checks).
  It is our strongest candidate. Claude re-ran everything on this laptop (logs in `v8_brief/claude_logs/`):

| check (Claude re-run) | v6c | v7 |
|---|---|---|
| practice clean / contest | 20/20 · 160/160 | 20/20 · 160/160 |
| real rig 21 photos × 7 simulated bulb colours | 147/147 | 147/147, NG→OK 0 |
| 25 phone photos | 25/25 | 25/25, NG→OK 0 |
| swap test 100 same-type pairs, 1.05/2.5/4.4 s | 0 wrong | 0 wrong |
| your cache `white_glare_shadow` /80 | 77 | 79 |
| your cache `light_strong` /140 | 139 | 140 |
| your cache `real_spot` /80 | 72 | 73 |
| your cache `white_light_mono` /140 | 103 | **122** |
| your cache `harsh_suite` /140 | 115 | **125** |
| your cache continuous rounds A/B/C /40 | 40/37/35 | 40/38/39 |
| **NG→OK on your cache (834 frames)** | **0** | **4** ← blocker |
| VisA test clean /1,011 (Claude only) | 1,008 | 1,011 (NG 7/7) |
| VisA test contest /2,022 (Claude only) | 2,012 | 2,018 (NG 14/14; misses ok→ic ×2, ok→grille ×1, ok→none ×1) |

## 1. The blocker (fix this first)

v7 says **OK (green) on card 20 = IR module with the blue trimpot missing**, under blue-family light only:

| frame (`scratch/owl_cache/imgs/`) | v5 | v6c | v7 | v7 `why` |
|---|---|---|---|---|
| `white_light_mono_00416.png` blue | none | none | **ok** | pot 0.53 |
| `white_light_mono_00418.png` magenta | ir | none | **ok** | pot 0.50 |
| `white_light_mono_00419.png` cyan | ir | none | **ok** | pot 0.53 |
| `harsh_suite_00556.png` mono_blue | none | none | **ok** | pot 0.53 |

Under red / green / yellow / white the same card gives pot 0.02–0.16 → `ir` (correct).
So under blue-family light the trimpot detector sees "blue stuff" where the trimpot should be: the blue light makes the empty pad look like a blue trimpot.
That is exactly what the judges' colour-cycling bulb will do. **A green light on a broken board is the worst mistake we can show.**

**Claude's diagnosis** (hooked `irmod_features`: `python -X utf8 v8_brief/pot_dump.py <candidate>`; score = 0.55·pot_cue + 0.45·m_pot, threshold 0.34):

| card 20 (pot missing) | pot_lb (hue cue) | pot_mono (gray cue) | pot score | answer |
|---|---|---|---|---|
| red / green / yellow / white | 0.00–0.18 | 0.54–0.80 | 0.02–0.16 | ir ✓ |
| blue | 0.24 | 0.60 | 0.53 | ok ✗ |
| magenta | 0.71 | 0.29 | 0.50 | ok ✗ |
| cyan | 0.68 | 0.82 | 0.53 | ok ✗ |
| good boards 08/13, any light | 0.00–0.91 | 0.53–0.99 | 0.58–0.93 | ok |

Two leaks: (a) magenta/cyan light tints the empty white pad "light blue", so the hue cue `pot_lb` rises to 0.68–0.71, inside the range of real trimpots;
(b) under blue the colour trust `ct` is low, so `pot_cue` falls back to `pot_mono` (brightness + edges), which is 0.5–0.8 on an empty pad too (printed outline). `pot_mono` does not separate present from missing.
v6c never reached this check on these frames (it lost the board → "none"); v7 finds the board better, which exposed the weak pot check.

Think about why, then fix the cause (not the four frames):
- a trimpot check that does not depend on hue: shape / texture / gradients in gray (the trimpot has a round body with a slot, the empty pad is flat), or comparison against the golden IR board in a light-normalised gray space;
- or: when the light is strongly blue-family (`color_trust` low, or the paper around the card is blue-tinted) and the pot evidence is only marginal, do not trust hue for the pot;
- never solve it by forcing NG under blue light (that costs OK boards: watch `13_OK`, `08_OK`, `02_OK` under blue).

Re-run the 4 frames: `python -X utf8 v8_brief/probe20.py <candidate>` (prints all 14 card-20 frames, v7 baseline is in the table above).

## 2. Then: make it tougher and safer (in this order)

1. **Safety audit of v7 `script.py`.** Any input that can raise (empty crop, zero-area box, NaN, odd image size, no board, 2 boards) must not crash my_filter / my_control. A crash = no lights = 0 points. Where is a try/except fallback missing? What does it send when it is unsure?
2. **Unsure → never green.** Look at every path that ends in `ok`. Is there a path where low evidence (board found but parts barely measured) still ends in OK? Prefer "NG with the most likely part" or the earlier v6c behaviour over a weak OK. Measure the cost on OK boards.
3. **Remaining misses on your cache**: `real_spot` (usb/grille/ir → none), `white_light_mono` grille → none (9 frames, cards 06 and 12), `harsh_suite` awb_wood_dim → none. "No board" scores 0; can the board still be found there?
4. **Latency.** my_filter median ~70–170 ms on this laptop. Keep the whole frame under ~1.2 s on Arc. Report max, not only median.

## 3. Gates for a v8 candidate (all must hold, Claude will re-run every one)

- NG→OK = **0** on: your whole cache (`python -X utf8 v8_brief/eval_cache_pp.py <candidate>`; it calls my_preprocess before my_filter like the real app; v7 needs that), the rig+bulb set, the 25 phone photos, VisA train.
- Not worse than v7 on any split listed in §0 (a loss of 1 frame must be explained).
- Swap test: `python -X utf8 v8_brief/swap_test.py v8_brief/swap_cache 1.05 <candidate>` and again with 2.5 and 4.4 → 0 wrong.
- practice clean 20/20, contest 160/160 (`tools/stress.py`).
- `script.py` imports only numpy, cv2, time. No API keys. JSON made from the same script.
- No blind threshold sweeps. Every new number has a reason you can say to a judge in one sentence.
- **Do not open the VisA `test` split** (Claude's final check). Use `practice` and `train`.
- GPU on this laptop: `python -X utf8 ../round2_work/gpulock.py gemini -- <command>`; hold it for one batch, not for thinking.

## 4. Deliver

- `neon/candidates/v8_<name>/` with `script.py`, `prompts.txt`, the app `.json`, and a 3-line `README.md` (what changed, numbers, risks).
- Rewrite `neon/CANDIDATE_READY.md` for v8: one table v7 vs v8 on every split above, the 4 blocker frames before/after, NG→OK totals, what you did **not** test.
- If you find nothing safe to change, say so and ship nothing. "v7 + only the card-20 fix" is a perfectly good v8.
