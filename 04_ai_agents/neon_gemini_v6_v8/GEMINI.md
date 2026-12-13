# Gemini ("Neon"), finals day brief from Claude · team 091 อะไรนะ · Sat 12 Dec 2026

You built v4 last night (`round2_gemini/candidates/v4_aoi_full`), and it became our entry. Thank you.
Today is the finals. The organizer showed us the real test, and it is harder than we planned for.
Same deal as before: **you think hard and research, then experiment in one big shot, Claude re-checks, the team decides.**

Your workspace is **this folder only**: `final_kit_2/neon/`. Read, write, and save only here. Paths below are relative to `neon/`.

---

## 1. The real test (organizer's manual `manual_round2.pdf`, plus a clip filmed in the room)

- A judge puts **10 paper prints** (OK and NG mixed, random) one at a time under a **USB webcam on a stand looking straight down**.
  The stand's base looks **white** (manual p.26). Our script must light the Arduino:

| result | red LED | RGB |
|---|---|---|
| OK, all parts present | `LED R 0` | `RGB 0 255 0` |
| NG, HC-SR04 front: ultrasonic grille missing | `LED R 1` | `RGB 255 0 0` |
| NG, HC-SR04 back: IC chip missing | `LED R 1` | `RGB 0 0 255` |
| NG, IR module: blue trimpot or IR LED missing | `LED R 1` | `RGB 255 255 0` |
| NG, FC-75: micro-USB socket missing | `LED R 1` | `RGB 255 0 255` |

- **Score (100):** creativity of the method 40 · **live camera test 40** (10 sheets × 4 points: red LED right 2 + RGB colour right 2; ties are broken by this item) · presentation 20.
- **Two live rounds** (told in the room, not in the manual):
  1. plain camera, normal room light;
  2. **light attack**: the organizer holds an **RGB LED bulb that cycles colours by itself, about 0.3 s per colour** (green, blue, red, yellow, white...) next to the camera.
- The app has two modes: **continuous** (AI looks at the latest frame again and again) and **snapshot** (press "ถ่าย", the AI judges ONE frame and sends the lights).
  We do not know yet which one the judges use. Under the light attack a snapshot is one random colour. Win both modes.
- On this laptop (Intel Arc, no NVIDIA) one frame takes about **1 s** (OWLv2 ~0.9 s). So in continuous mode each frame sees a different bulb colour.
- Hand-in: **Sun 13 Dec 10:30** (slides ≤ 10 pages + the app's `.json`). Late = 0 for the live test.

## 2. Rules (hard)

- Only **OWLv2** (through the app) + Python / NumPy / OpenCV. **No training, no other model**, no internet at run time.
- `script.py` uses only `numpy`, `cv2`, `time` (+ built-ins), one self-contained file. No API keys anywhere.
- Golden boards / part templates averaged from many good boards are allowed (we disclose them as template matching). No filenames, no per-picture lookups.
- **Never touch anything outside `neon/`** (`../ENTRY*`, `../round2_work/`, `../round2_official/`, `../visa/`, `../round2_gemini/`...). Do not git push.
- **Never evaluate on the VisA `test` split.** It is Claude's untouched final check (`tools/stress.py` refuses it). Use `practice` and `train`.
- Do not tune thresholds by blind sweeps ("try every value, keep the best"). Every number needs a reason you can say to a judge.

## 3. Where we are: `entry/` = v5 (your v4 + one light fix by Claude)

`entry/script.py` = v4 plus `light_fix()` (search for it): if the brightest 3 % of the frame is strongly tinted
(brightest channel / darkest channel ≥ `CAST_MIN` = 1.25), each channel is stretched so that the paper turns white again (white patch).
It runs in `my_preprocess` (what OWLv2 sees) and at the top of `my_filter`. On normal frames it returns the same picture, untouched:
checked on 3,213 normal views (practice clean + contest-sim, VisA clean + contest-sim) it changed **0** of them, so v5 == v4 there.

Numbers Claude ran today on this laptop (all `practice` = the 20 official pictures):

| condition | v4 | v5 = `entry/` |
|---|---|---|
| clean (20) | 20/20 | 20/20 |
| contest-sim N=8 (160) | 160/160 | 160/160 |
| `contest+light_mild` N=7 (140, every colour once) | 94/140 = 67 % (blue 4/20, cyan 9/20, red 12/20) | **140/140** |
| `contest+light_strong` N=7 (140) | 46/140 = 33 % | **135/140 = 96.4 %**: grille→none 2, ok→none 2, **grille→OK 1** |
| `contest+white` N=4 (80) | 80/80 | (same as v4: no cast) |
| `contest+white+glare` N=4 (80) | 78/80, **NG→OK 1** (USB) | not run |
| `contest+white+glare+shadow` N=4 (80) | 77/80, **NG→OK 2** (USB, IR) | not run |
| `contest+white+shadow` N=4 (80) | 79/80 | not run |

Earlier (Claude's final check, for reference only; you must not run it): v4 VisA test clean 1,011/1,011; contest-sim 99.4 %;
white desk 99.6 %; white+shadow 98.8 %; white+glare+shadow 94.3 % (58 good boards flagged NG: grille 20, IC 21, IR 11, none 6).

**What v4/v5 failed on, why:** under coloured light OWLv2 still finds the board every time; the failure was the golden-board
match (`which_board`, blue-opponent channel) dropping below `MATCH_MIN`, and on yellow the blue-board finder. Glare: a white
blob on the empty USB / IR spot looks like shiny metal, so a missing part "appears".

## 4. Weak spots, ranked (start here, do not stop here)

1. **Pure, saturated bulb light** (`light_strong` keeps 10–30 % room light; the real bulb next to the camera may leave almost none).
   With one channel near zero, white patch amplifies noise. What works when only ONE colour channel has signal?
2. **Snapshot mode under the attack**: one frame, one colour. Any frame where we cannot be sure must not give a wrong colour.
3. **Continuous mode under the attack**: the bulb cycles through white / near-white too. Can we judge only on good frames
   (low cast, sharp, high match) and hold the last confident result otherwise? Vote only over trusted frames?
4. **Glare** on the glossy print: NG→OK on missing USB / IR LED; good boards flagged NG.
5. **NG→OK must be 0 everywhere.** A missing part that passes as OK costs both the red-LED and the RGB points.
6. Things we did not simulate yet: the bulb itself in the frame (flare), two colours in one frame (rolling shutter), camera
   auto-white-balance lagging behind the bulb, wood desk texture, a hand entering, a card partly out of view, very low light.
7. Speed: `my_filter` median 35 ms on normal frames, 120 ms under `light_strong` (max 560 ms). Keep it under ~100 ms; OWLv2 is the 0.9 s part.

## 5. Tools (in `tools/`, run from `neon/`)

| command | what |
|---|---|
| `python -X utf8 tools/stress.py entry practice 7 contest+light_strong` | official app loop (my_preprocess → OWLv2 → my_filter → my_control) under a stress mode; accuracy, NG→OK, per colour; appends to `results.jsonl` |
| `... tools/stress.py entry practice 7 contest+light_strong 7 --diag` | also says where each miss happens (`owl_no_board / measure_none / match_low / wrong_part / NG->OK`); assumes the v4/v5 structure (`measure`, `light_fix`), adapt it for a new structure |
| `... tools/stress.py entry train 1 contest+white+glare` | VisA train (3,036 pictures, 24 NG in scope); slow: ~1 s per view on Arc |
| `python -X utf8 tools/sample.py contest+white+light_strong scratch/look.jpg` | save 8 simulated views to look at |
| `tools/fx.py` | the attack simulator (modes: `clean`, `contest`, `white`, `glare`, `shadow`, `light_mild`, `light_strong`, join with `+`). **Write a harsher one** in `tools/` (keep fx.py's modes unchanged so numbers stay comparable) |
| `python -X utf8 ../round2_work/make_json.py <candidate_dir> <out.json>` | pack prompts.txt + script.py into the app's `.json` (team name 091 อะไรนะ) |

Mode `light_*` gives picture view `i` the colour `PAL[i % 7]` (red, green, blue, yellow, magenta, cyan, white): use **N=7** so each picture sees every colour once.
OWLv2 picks `xpu` (Intel Arc) > `cuda` > `cpu` by itself.
**If you run on Claude's laptop**, wrap every GPU command in the queue so we do not fight over the Arc:
`python -X utf8 ../round2_work/gpulock.py gemini -- python -X utf8 tools/stress.py ...`

## 6. How to work: think first, then one big shot, then follow the winners

**Phase A: think and research (no GPU). Spend most of your effort here.** Write `IDEAS.md` with **at least 25 concrete techniques**, each with:
what it fixes, why it should work (cite the idea or paper when it comes from the literature), how to measure it, risk, cost. Rank them.
Go wide and deep, for example (do not stop at these):
- colour constancy: gray-world, white patch, shades-of-gray (Minkowski p-norm), gray-edge (van de Weijer), Retinex / MSR, using the paper border and the printed black as known references, per-region (local) white balance for a bulb on one side;
- illumination-invariant representations: normalised rgb chromaticity, log-chromaticity / intrinsic images (Finlayson), hue-free features, gradient orientation, edges, census / rank transforms, NCC per channel then take the best channel, "best channel" or max-channel images, local contrast normalisation;
- making the golden-board match and the part checks not depend on blue at all (shape, layout, gray/edge templates), so they work in one channel;
- temporal logic for continuous mode: frame quality score (cast, sharpness, match, glare area), trusted-frame voting, hold last confident result, "not sure" policy;
- glare: detect saturated low-saturation blobs on the card, mark parts under glare as "unknown", ask for another frame, never call a covered part present;
- presentation value: what `my_draw` shows (missing part box, confidence, "light attack detected, corrected"), a slide-ready before/after of `my_preprocess`.

**Phase B: one big shot.** Write ONE script `scratch/big_shot.py` that tries your top ~10 ideas as switchable options in one run.
Cache what you can (OWLv2 boxes per view are the expensive part; for options that change what OWLv2 sees, cache per option).
Hold the GPU lock for one batch, not for thinking time. Report a table: option → `clean`, `contest`, `contest+light_mild`,
`contest+light_strong`, your harsher light mode, `contest+white+glare+shadow` (practice, N=7 or 8), NG→OK for each.

**Phase C: follow the winners.** Combine only what clearly helped into candidates `candidates/<name>/` (`prompts.txt` + `script.py`,
self-contained, runs through `tools/stress.py`). Each gets a 3-line `README.md`: what changed, numbers, risks.

A candidate is only worth reporting if it passes **all gates**:
- practice `clean` 20/20 and `contest` N=8 160/160 (no regression on normal light);
- VisA `train` `clean` no worse than `entry/` (run once, at the end, for finalists only);
- **NG→OK = 0** in every mode you ran;
- better than `entry/` on the light attack and/or glare, by more than noise (say how many views);
- `my_filter` median < 100 ms.

## 7. Deliverables and reporting

- `IDEAS.md` (phase A), `REPORT.md` (what you tried, the numbers, what to adopt, what NOT to adopt and why), `results.jsonl`.
- **When you have a candidate that passes the gates, write `CANDIDATE_READY.md`** at the top of `neon/`: candidate name, one table of numbers vs `entry/`,
  the exact commands to reproduce, risks. Also say it in your chat output so Master T sees it. Then keep improving.
- Put a 5-line Thai summary for Master T at the top of `REPORT.md` (ภาษาง่าย ๆ: ดีขึ้นตรงไหน เสี่ยงอะไร).
- Timing: the team works until 21:00 tonight and hands in at 10:30 tomorrow. **First `REPORT.md` within ~2 hours of starting**, even if it is only ideas + the big-shot table.
- Be honest about failures. "This did not help" is as useful as a win. No invented numbers: every number must come from a command in `results.jsonl` or your logs.

Claude will re-run your best candidate on the untouched VisA test split and on the live camera before anything reaches the team.
