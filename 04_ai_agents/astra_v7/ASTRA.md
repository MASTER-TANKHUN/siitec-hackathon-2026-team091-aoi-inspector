# Astra 6.3, finals brief from Claude · team 091 อะไรนะ · Sat 12 Dec 2026

You are the third mind on this problem. Claude built the current entry, and Gemini is already working on its own ideas in `../neon/`.
We want **different** ideas from you, not a copy of theirs.

**Read first, so you do not repeat work already done:**
1. this file;
2. our latest experiments up to v5b: section 3–4 below, `../READY.md` (Claude's status file, Thai), `../neon/FROM_CLAUDE.md`, `../ENTRY_v5b_both/script.py`;
3. **Gemini's work so far** (section 3b below is a summary): `../neon/IDEAS.md`, plus `../neon/REPORT.md`, `../neon/CANDIDATE_READY.md` and `../neon/results.jsonl` when they exist.

**Right now: THINK ONLY.** Do Phase A (section 6) and write `IDEAS.md` and `PLAN.md`, then stop and say so.
Do not run OWLv2 or use the GPU until Master T says **"go"**. When he does, run the plan, and your best result becomes candidate **v7**.

Your workspace is **this folder only**: `final_kit_2/astra/`. Read, write, and save only here. Paths below are relative to `astra/`.

---

## 1. The real test (organizer's manual `manual_round2.pdf`, plus a clip filmed in the room)

- A judge puts **10 paper prints**, OK and NG mixed in random order, one at a time under a **USB webcam on a stand looking straight down**.
  Each print is a VisA PCB picture, about palm size. The stand's base looks **white** (manual p.26). Our script must light the Arduino:

| result | red LED | RGB |
|---|---|---|
| OK, all parts present | `LED R 0` | `RGB 0 255 0` |
| NG, HC-SR04 front: ultrasonic grille missing | `LED R 1` | `RGB 255 0 0` |
| NG, HC-SR04 back: IC chip missing | `LED R 1` | `RGB 0 0 255` |
| NG, IR module: blue trimpot or IR LED missing | `LED R 1` | `RGB 255 255 0` |
| NG, FC-75: micro-USB socket missing | `LED R 1` | `RGB 255 0 255` |
| no board | `LED R 0` | `RGB 0 0 0` |

- **Score (100):**
  - creativity of the method: 40
  - **live camera test: 40.** 10 sheets × 4 points (red LED right 2 + RGB colour right 2). Ties are broken by this item.
  - presentation: 20 (5 minutes)
- **Two live rounds** (told in the room, not in the manual):
  1. plain camera, normal room light;
  2. **light attack**: the organizer holds an **RGB LED bulb that cycles colours by itself, about 0.3 s per colour** (green, blue, red, yellow, white, ...) right next to the camera.
- The app has two modes. We do not know yet which one the judges use, so win both:
  - **continuous**: the AI looks at the latest frame again and again;
  - **snapshot**: press "ถ่าย", and the AI judges ONE frame and sends the lights. Under the light attack that frame has one random colour.
- On this laptop (Intel Arc, no NVIDIA) one frame takes about **1 s** (OWLv2 ~0.9 s). In continuous mode each frame sees a different bulb colour.
- Hand-in: **Sun 13 Dec 10:30** (slides ≤ 10 pages + the app's `.json`). Late = 0 for the live test.

## 2. Rules (hard)

- Only **OWLv2** (through the app) + Python / NumPy / OpenCV. **No training, no other model**, no internet at run time.
- `script.py` uses only `numpy`, `cv2`, `time` (+ built-ins), one self-contained file. No API keys anywhere.
- Golden boards and part templates averaged from many good boards are allowed (we disclose them as template matching). No filenames, no per-picture lookups.
- **Never write anything outside `astra/`.** You may READ `../round2_work/`, `../round2_official/`, `../ENTRY_v5b_both/`, `../real_photos/` and the real photos (section 4).
  `../neon/` is Gemini's live workspace: read it as much as you like, never write there. Do not git push.
- **Never evaluate on the VisA `test` split.** It is Claude's untouched final check (`tools/stress.py` refuses it). Use `practice` and `train`.
- No blind threshold sweeps ("try every value, keep the best"). Every number needs a reason you can say to a judge.

## 3. Where we are

### `entry/` = v5, the current entry
v5 = Gemini's v4 + `light_fix()` (search for it). If the brightest 3 % of the frame is strongly tinted
(brightest channel / darkest channel ≥ `CAST_MIN` = 1.25), each channel is stretched so the paper turns white again (white patch).
It runs in `my_preprocess` (what OWLv2 sees) and at the top of `my_filter`.

The v4 pipeline, inside `entry/script.py`:
1. OWLv2 finds the board box.
2. White balance using the blue board and the white paper.
3. Homography onto a golden board.
4. `which_board`: golden-board match on a blue-opponent channel, `MATCH_MIN` = 0.40.
5. Part checks for each board type.
6. Weighted voting across frames (`VOTE` = 5, 2 s window, `HOLD_SEC` = 0.7).

### `ref_v5b/` = v5b, the backup option
v5b judges two views, the raw frame and the `light_fix` frame (function `pick_view`). If any view sees a part missing, the answer is NG.

### Numbers Claude ran today on this laptop (`practice` = the 20 official pictures)

| condition | v4 | v5 = `entry/` | v5b = `ref_v5b/` |
|---|---|---|---|
| clean (20) | 20/20 | 20/20 | 20/20 |
| contest-sim N=8 (160) | 160/160 | 160/160 | 160/160 |
| `contest+light_mild` N=7 (140) | 94/140 = 67 % | 140/140 | 137/140 (3 good boards called NG) |
| `contest+light_strong` N=7 (140) | 46/140 = 33 % | 135/140, **NG→OK 1** (grille under green) | 135/140, **NG→OK 1** (same view) |
| `contest+white+glare` N=4 (80) | 78/80, **NG→OK 1** (USB) | = v4 (no colour cast) | not run |
| `contest+white+glare+shadow` N=4 (80) | 77/80, **NG→OK 2** (USB, IR) | = v4 | not run |

- v5 left 0 of 3,213 normal simulated views changed (practice and VisA test, clean and contest-sim). So on normal light v5 == v4.
- Claude's VisA test check for v4, for reference only (you must not run it):
  - clean 1,011/1,011
  - white desk 99.6 %
  - white + shadow 98.8 %
  - white + glare + shadow 94.3 %: 58 good boards flagged NG
- `my_filter` speed: v5 median 35 ms on normal frames and 120 ms under `light_strong`; v5b about 130 ms under light.

**Why v4 failed under coloured light:** OWLv2 still finds the board every time. The golden-board match drops below
`MATCH_MIN` (worst under blue, then cyan and red), and under yellow the blue-board finder fails. Glare: a white
blob on an empty USB or IR spot looks like shiny metal, so a missing part "appears".

## 3b. What Gemini is already doing (`../neon/`, as of 13:05 · no candidate yet · read `../neon/IDEAS.md` for the details)

Gemini's top 10, all aimed at the same pipeline (`entry/` v5):
1–2. **Forward-model relighting**: RGB golden boards and RGB part templates built from VisA `train`, relit by the estimated lamp colour, instead of correcting the picture.
3. **Anti-glare gating** for the USB and IR LED checks (a smooth white blob must not count as a part).
4. **Spatially varying light field** + robust white patch (`spatial_light_fix`); later added **card-local planar spotlight calibration** (16 sectors, IRLS plane fit).
5. **Noise-aware gain cap** + maximum-ratio combining of channels into one monochrome image.
6. **Colour-free board finder** (`find_board_mono`), because `find_board` needs blue.
7. **Quality-weighted continuous voting**. Gemini found that `HOLD_SEC` 0.7 s is shorter than one Arc frame (~1 s), so the hold never bridges a bad frame.
8–9. Glare-detrended grille scoring; colour-free IC and trimpot checks.
10. 3× faster `find_board` (half resolution, cached HSV).

Gemini's ranks 11–31 include: flare subtraction, an explicit glare map with "unknown" parts, gradient golden board, shades-of-gray / gray-edge, rolling-shutter rows, log-chromaticity, hand masking, cards clipped at the edge, census transform, best-channel NCC, a new HUD for `my_draw`.

Gemini's simulator `../neon/tools/fx_harsh.py` adds: `light_mono` (0–5 % room light), `flare`, `rolling`, `awb_lag`, `wood+hand+clip`, `dim`.
Its big shot caches OWLv2 boxes once (`../neon/scratch/cache_owl.py`), then ablates options on CPU.

**So do NOT spend your effort re-doing these.** If you believe one of them is wrong, or you have a clearly better version, say why in `IDEAS.md`.
Your lane is in section 6.

## 4. Real photos: the most valuable data you have

**All real images we have (read-only, do not copy them into `candidates/`):**

| path | what | truth |
|---|---|---|
| `C:/Users/USER/Downloads/slop/*.jpg` (25) | team's phone photos of real printed cards, normal room light + 9 lit by a coloured phone light | all `01 NG` (IC missing) except `43293_0` = `13 OK` |
| `C:/Users/USER/Downloads/slop/ไฟ/43257_0.jpg` … `43262_0.jpg` (6) | the organizer's RGB bulb, photographed in the room | no card |
| `../real_photos/organizer_cards/card01_NG_ic_on_wood.webp` | one real card on the venue's wood desk, far view | `01 NG` (IC missing) |
| `../real_photos/organizer_cards/card01_NG_and_card13_OK_on_wood.webp` | two real cards on the wood desk, angled view | `01 NG` + `13 OK` (IR module) |
| `C:/Users/USER/Downloads/818741719.929681.mp4` | clip filmed in the room: the light attack with the colour-cycling bulb | (video; use `cv2.VideoCapture` to read frames) |
| `../round2_official/pictures/*.jpg` (20) | the organizer's 20 practice pictures (digital, not photos) | in the file name `NN_OK` / `NN_NG` |

Real cards: a white paper border, a dark grey or green photo background, the board in the middle, and the label (`01 NG`, `13 OK`) printed in small type on the border. **Never read that label**: it is the answer, and using it breaks the rules.
Claude's v5 run on the two organizer photos: card 01 → `ic`, card 13 → `ok`, right at all 6 rotations when cropped like the rig; the far full view was 4/6 (the board is too small: "MOVE CLOSER").

`C:/Users/USER/Downloads/slop/`: 25 phone photos of real printed cards, taken by the team. Read-only.
- Truth: every card is `01 NG` (IC missing) except `43293_0`, which is `13 OK`.
- Coloured light: `43296_0` to `43304_0` (9 photos).
- `slop/ไฟ/`: 6 photos of the organizer's actual bulb.

Script: `../real_photos/run_slop_crop.py`. It finds the board with OWLv2, crops 4:3 so the board is about 1/3 of the width, resizes to 640×480 like the rig, and judges each photo as one snapshot.
Run it from `../round2_work/`: `python -X utf8 ../real_photos/run_slop_crop.py C:/Users/USER/Downloads/slop <out_dir> <entry dirs...>`. Put `<out_dir>` inside `astra/`.

| entry | right /25 | coloured light /9 | NG→OK |
|---|---|---|---|
| v4 | 16 | 4 | 0 |
| v5 = `entry/` | 21 | 8 | **2** (`S__4628488_0`, `S__4628493_0`) |
| v5b = `ref_v5b/` | **23** | 8 | **0** |

- **Why v5 failed:** the phone's auto white balance makes the paper bluish in normal light (brightest-3 % ratio 1.21–1.48 on 9 of the 16 normal photos), so the global fix fired on normal photos and hid 2 missing ICs.
- **Wrong in all three:** `43300_0` (blue light, board not found) and `S__4628485_0` (hand and phone over the card).
- Caution: 25 photos of only 2 card types is a small set. Do not tune to it. Use it as a sanity check and as a guide to what real light looks like.

### Physics of the attack light (Claude, measured from these photos)
- **The bulb:** a frosted RGB LED A-bulb (~6 cm) held by hand right next to the camera stand. The rim shows a saturated colour. The centre is clipped white by the camera, so the white core is NOT white light.
- **The light on the desk beside a card**, measured as extra light / room light, per channel:
  - red photos (43299, 43302): R +0.27–0.29, G 0, B 0
  - green photos (43297, 43304): R 0, G +0.29–0.37, B ≤ 0.04
  - "purple" photos (43296, 43298, 43300, 43301, 43303): R 0, G 0, B +0.50–0.69
  - Caution: these 9 photos used a phone light, not the organizer's bulb. Both are RGB LEDs, so the narrow-band finding should carry over; the strength may not.
- What this means:
  1. **The lamp is narrow-band: ONE channel only** (cross-talk ≤ ~12 %). "Purple" is a blue lamp on red-brown wood, not a magenta lamp.
  2. **It is a spot**: strongest on the near side of the card, almost normal on the far side. A global white balance is the wrong model.
  3. **The camera reacts globally**: next to a blue lamp the R and G channels fall 10–30 % (auto exposure and auto white balance). A webcam does the same, and it lags behind the 0.3 s colour cycle.
  4. The cycle includes a white step, so in continuous mode some frames are nearly normal.
- A sim closer to reality than `tools/fx.py light_*`:
  - lamp colour: one of R, G, B, or white;
  - source just outside the card, 0.5–2 card lengths away, irradiance ∝ cosθ / d²;
  - lamp / room = 0.3–0.7 at the near card edge (stress: up to 2);
  - then a global gain drop of 0–30 % on the other two channels (AWB);
  - then the usual camera chain.

## 5. Tools (in `tools/`, run from `astra/`)

| command | what |
|---|---|
| `python -X utf8 tools/stress.py entry practice 7 contest+light_strong` | official app loop (my_preprocess → OWLv2 → my_filter → my_control) under a stress mode; accuracy, NG→OK, per colour; appends to `results.jsonl` |
| `... tools/stress.py entry practice 7 contest+light_strong 7 --diag` | also says where each miss happens (`owl_no_board / measure_none / match_low / wrong_part / NG->OK`); assumes the v5 structure (`measure`, `light_fix`) |
| `... tools/stress.py entry train 1 contest+white+glare` | VisA train (3,036 pictures, 24 NG in scope). Slow: ~1 s per view on Arc |
| `python -X utf8 tools/sample.py contest+white+light_strong scratch/look.jpg` | save 8 simulated views to look at (CPU only, allowed in Phase A) |
| `tools/fx.py` | the attack simulator. Modes: `clean`, `contest`, `white`, `glare`, `shadow`, `light_mild`, `light_strong`, joined with `+`. Write your own harsher one in `tools/`, and keep fx.py's modes unchanged so numbers stay comparable |
| `python -X utf8 ../round2_work/make_json.py <candidate_dir> <out.json>` | pack `prompts.txt` + `script.py` into the app's `.json` (team name 091 อะไรนะ) |

- Mode `light_*` gives view `i` the colour `PAL[i % 7]` (red, green, blue, yellow, magenta, cyan, white). Use **N=7** so each picture sees every colour once.
- OWLv2 picks `xpu` (Intel Arc) > `cuda` > `cpu` by itself.
- **On this laptop**, Claude and Gemini share the one GPU. Wrap every GPU command in the queue:
  `python -X utf8 ../round2_work/gpulock.py astra -- python -X utf8 tools/stress.py ...`

## 6. How to work

### Phase A, NOW: think and research (no GPU). Spend most of your effort here.

Read `entry/script.py`, `ref_v5b/script.py` and `../neon/IDEAS.md` fully first, and look at the real photos and the bulb photos.

Write `IDEAS.md` with **at least 20 concrete techniques**, ranked. For each one give:
- what it fixes;
- why it should work (cite the paper or known method when there is one);
- how to measure it;
- risk;
- cost (ms per frame, lines of code);
- **overlap with Gemini**: none / partial (say what is different) / same.

**Your lane: things Gemini is NOT doing.** Gemini works on making our hand-made OpenCV checks survive the light.
Please push these instead:
1. **Use OWLv2 itself as a second witness.** Today OWLv2 only finds the board (`prompts.txt` has 3 board prompts), and every part decision is hand-made OpenCV.
   OWLv2 was trained on huge varied photos, so it may be much less sensitive to a colour cast than our pixel rules.
   The app allows it: `prompts.txt` can have several `[label]` headings, and each detection reaches `my_filter` as `{"label", "score", "box"}`. The organizer's own template even uses a `[grille]` label.
   Read `../round2_official/siitec_app.py` (lines ~334–560: prompt format, `THRESHOLD`, `my_filter` / `my_draw` contract) and `../round2_work/common.py` (our offline copy of the loop) before you plan.
   Ideas: part prompts ("an integrated circuit chip", "a micro USB port", "an ultrasonic sensor", "a blue potentiometer", "an infrared LED"), and checking their boxes or scores inside the expected part zone.
   This must stay inside the rules: OWLv2 only, through the app, no training. One OWLv2 call per frame, so more prompts must not slow the frame much: measure it.
2. **An independent red team.** Build your own attack simulator from the measured physics (section 4: one-channel spot, falloff, AWB drop, lag, white step), calibrated against the 9 lit real photos, NOT copied from `../neon/tools/fx_harsh.py`.
   Then use it to attack `entry/`, `ref_v5b/` and Gemini's candidate when it appears. Bugs that two independent simulators both find are the real ones.
3. **The app as the judges will run it.** Snapshot vs continuous, timing at ~1 s per frame, what happens in the first 1–3 frames after a card is swapped, a hand entering, the card sliding.
   Write the decision rule per mode from the scoring: each sheet is 2 points for the red LED + 2 for the RGB colour, so an NG with the wrong NG colour still earns 2, but NG→OK earns 0.
4. **The two real failures no one has fixed:** the board not found under blue light (`43300_0`) and a hand over the card (`S__4628485_0`). Look at them closely and say what would fix each.
5. **Presentation value** (creativity is 40 points): what story wins a judge in 5 minutes, what `my_draw` should show live, which one picture goes on a slide.
6. Anything else you think we all missed. Wild ideas are welcome in `IDEAS.md`; `PLAN.md` must stay realistic.

Then write `PLAN.md`: the ONE experiment script you will run when Master T says "go".
- Your top ~8 ideas as switchable options in one script `scratch/big_shot.py`.
- What you will cache (OWLv2 is the expensive part; part prompts change the OWLv2 call, so cache per prompt set).
- Which modes and sizes, and how long you expect it to take on Arc at ~1 s per OWLv2 call. Gemini and Claude share the GPU, so keep the GPU part short.

Phase A ends here. **Stop, and tell Master T in Thai:** IDEAS.md and PLAN.md are ready, the top 5 ideas in one line each, and the run time of the plan.

### Phase B, only after Master T says "go": one big shot
Run `scratch/big_shot.py` under `gpulock.py astra`. Hold the GPU lock for one batch, not for your thinking time.
Report one table: option → `clean`, `contest`, `contest+light_mild`, `contest+light_strong`, your harsher light mode, `contest+white+glare+shadow` (practice, N=7 or 8), plus NG→OK for each.

### Phase C: candidate v7
Combine only what clearly helped into `candidates/v7_<short_name>/` (`prompts.txt` + `script.py`, self-contained, runs through `tools/stress.py`).
Add a 3-line `README.md`: what changed, numbers, risks. If you try several, name them `v7a`, `v7b`, ..., and pick one as **v7**.

**Gates.** v7 is only worth reporting if it passes all of them:
- practice `clean` 20/20 and `contest` N=8 160/160 (no regression on normal light);
- **NG→OK = 0** in every mode you ran;
- real photos (section 4): at least v5b's 23/25 with NG→OK = 0;
- better than `entry/` AND `ref_v5b/` on the light attack and/or glare, by more than noise (say how many views);
- if Gemini has a candidate by then, include it in the same table (read-only, run it from `../neon/candidates/...`).
- `my_filter` median < 100 ms;
- VisA `train` `clean` no worse than `entry/` (run once, at the end, for the finalist only).

## 7. Deliverables and reporting

- Phase A: `IDEAS.md`, `PLAN.md`.
- After "go": `REPORT.md` (what you tried, the numbers, what to adopt, what NOT to adopt and why) and `results.jsonl`.
- **When v7 passes the gates, write `CANDIDATE_READY.md`** at the top of `astra/`:
  - the name `v7` and its folder;
  - one table of numbers vs `entry/` (v5) and `ref_v5b/` (v5b);
  - the exact commands to reproduce;
  - the risks.

  Also say it in your chat output so Master T sees it. Then keep improving.
- Put a 5-line Thai summary for Master T at the top of `REPORT.md` and `CANDIDATE_READY.md` (ภาษาง่าย ๆ: ดีขึ้นตรงไหน เสี่ยงอะไร).
- Timing: the team works until 21:00 tonight and hands in at 10:30 tomorrow. After "go", the first `REPORT.md` is due within ~2 hours.
- Be honest about failures. "This did not help" is as useful as a win. No invented numbers: every number must come from a command logged in `results.jsonl` or your logs.

Claude will re-run v7 on the untouched VisA test split, the real photos, and the live camera before anything reaches the team.
