# Gemini, round 2 (finals) brief from Claude · team 091 อะไรนะ · 11 Dec 2026 evening

You helped us win round 1 (your phase-7 work became v8, and your `e_tan` bottle rule became v9 = 0.994, the submitted version).
The finals are tomorrow (12–13 Dec). Same deal as before: **you think hard and experiment, Claude re-checks, the team decides.**

Your workspace is **this folder only**: `D:/_siit_hack2026/round2_gemini/`. Work, write and save only here.

---

## 1. The task (from the organizer's app guide)

A judge puts a **paper print** of a circuit-board photo under a **webcam**. Our code must decide OK or NG and show it with an Arduino's lights.
Boards: 4 types from the VisA dataset (Amazon). Practice: 20 pictures in `../round2_official/pictures/` (`NN_OK.jpg` / `NN_NG.jpg`).

| result | red LED | RGB |
|---|---|---|
| OK, all parts present | `LED R 0` | `RGB 0 255 0` |
| NG, HC-SR04 front: ultrasonic grille missing | `LED R 1` | `RGB 255 0 0` |
| NG, HC-SR04 back: IC chip missing | `LED R 1` | `RGB 0 0 255` |
| NG, IR module: blue trimpot or an IR LED missing | `LED R 1` | `RGB 255 255 0` |
| NG, FC-75 charger: micro-USB socket missing | `LED R 1` | `RGB 255 0 255` |

The team edits two files in the official app (`../round2_official/round2.ipynb`, code in `siitec_app.py`):
`prompts.txt` (OWLv2 text queries under `[label]`) and `script.py` with `my_preprocess(image)`, `my_filter(image, detections)`,
`my_control(found, sensors) -> list of Arduino commands`, `my_draw(image, found, answers)`.
The app runs, per camera frame: `my_preprocess` → `owl.find(prompts, negatives, threshold=0.05)[:50]` → `my_filter` → `my_control`.
`script.py` is `exec`'d with `np`, `cv2`, `time` available.

**There is no hidden scorer in the repo.** Scoring criteria are announced tomorrow 13:00. Assume two kinds of score, and win both:
1. **Code score**: the saved `.json` (prompts + script) may be run on more VisA-like pictures (clean photos, 640×480, like the practice ones).
2. **Live score**: printed paper under a real webcam: any rotation, tilt, distance, uneven light, glare, auto-exposure, faded colours, blur, desk colour, card border, maybe a hand or a shadow. Snapshot mode or continuous mode.

## 2. Rules (hard, from the organizers)

- The only AI model allowed is OWLv2 (through the app). **No training**, no other models, no internet at run time.
- `script.py` may use only `numpy`, `cv2`, `time` (+ Python built-ins). It must stay one self-contained file.
- No memorising test pictures (no filenames, no per-image lookups). Averages of many good boards ("golden board", like factory AOI) are OK; we disclose them openly.
- Never modify anything outside `round2_gemini/`: `../round2_work/`, `../round2_official/`, `../visa/`, `../final_kit*/`, `../round1_work/`.
- **Never evaluate on the VisA `test` split** (`visa.items("test")`, `evaluate.py ... test ...`). It is Claude's untouched final check. Use `train` and `practice` only.

## 3. What exists now (Claude's v3, in `entry/`)

Read `entry/script_body.py` first (it is `entry/script.py` minus the two data blocks).

1. OWLv2 finds a `[board]` box.
2. OpenCV finds the blue board inside that box (and inside the white paper card if one is seen; card test guarded against white silkscreen boxes), rotates it upright (`minAreaRect`).
3. **Golden board match**: a 32×12 gray grid + blue-mask grid, averaged over 60 good VisA-train boards per type, compared under 4 flips → board type + orientation (`which_board`).
4. **Part checks at fixed positions** (`ZONES`, fractions of the board): each part gets a score from shape (NCC vs the mean part patch, `PARTS`) and/or colour relative to the board's own colour (`part_scores`). Below `T[...]` = missing.
5. Continuous mode: vote over the last 5 frames.

Numbers so far:
| what | result |
|---|---|
| OWLv2 alone telling the 4 board types apart | 2/20 |
| v0 = organizer's template script | practice 40% · contest-sim 32.5% |
| v2 = hand colour/shape rules | practice 90% · contest-sim 45.6% |
| v3 board-type match under contest-sim | ~97.5% |
| v3 "board found wrong" (golden match < 0.45) under contest-sim | 24% → 3.75% after fixes |
| v3 practice (thresholds are provisional, Claude is tuning them on VisA train right now) | 20/20 |

Known weak spots (start here, but do not stop here):
- **Grille** under blur: the fine mesh texture disappears; a white plastic cylinder (practice `07_NG`) looks like a transducer at low resolution.
- **Black LED** on dark or green backgrounds; the clear LED is hard to see on light desks.
- **Board localisation** on blue/purple desks, small boards (IR module is small), a card that is only partly in view.
- Thresholds near the edge (`thresh.py` prints the gap between OK p1 and NG max per feature).
- Speed: the contest laptop has **no NVIDIA GPU** (Intel CPU + Intel Arc). OWLv2 on CPU ≈ 2–5 s per frame, so Colab T4 is the main plan and CPU snapshot mode is the fallback. `my_filter` itself is ~17 ms; keep it under ~50 ms.

## 4. Tools (all in `../round2_work/`, run them from this folder so outputs land here)

| command | what |
|---|---|
| `python ../round2_work/evaluate.py entry practice 1 0` | full app loop on the 20 practice pictures, accuracy + mistakes; appends to `results.jsonl` |
| `python ../round2_work/evaluate.py entry practice 8 1.0 [seed]` | same, each picture as 8 **contest-sim** views (`aug.contest_view`: print → card → desk → rotate/tilt/scale → light → blur → noise → JPEG) |
| `python ../round2_work/evaluate.py entry train 1 0` | VisA train 75% (3,036 pictures, 24 NG), clean |
| `python ../round2_work/evaluate.py entry train 1 1.0` | VisA train under contest-sim |
| `python ../round2_work/featset.py entry train 1 0 f.csv` then `python ../round2_work/thresh.py f.csv` | every feature per picture → OK/NG gap per feature |
| `python ../round2_work/make_tmpl2.py out.jpg > entry/tmpl_block.txt` · `make_parts.py > entry/parts_block.txt` · `bash entry/build.sh` | rebuild golden boards / part patches from VisA train |
| `python ../round2_work/viz.py KEY mask N out.jpg`, `vizrows.py`, `lowmatch.py` | look at what the code sees |
| `../round2_work/aug.py` | the contest simulator; you may write a **harsher** one in your folder (glare, shadow, hand, motion blur, partial card, low light, auto white balance, a phone-camera moiré) |
| `../round2_work/visa.py` | VisA labels: in-scope NG = grille 10, IC 5, IR/trimpot 6, USB 10 (relabelled by eye from masks); the rest of VisA "missing" (pins, resistors) is out of scope |

### GPU: one GPU, two AIs → **always queue**
Wrap **every** command that loads OWLv2 or uses the GPU:
```
python ../round2_work/gpulock.py gemini -- python ../round2_work/evaluate.py entry train 1 0
```
It waits while Claude holds the GPU and frees the lock even if your command crashes. Queue history: `../round2_work/gpu_queue.log`.
Hold the lock for one batch, not for thinking time. CPU-only work (OpenCV on cached crops, reading CSVs) needs no lock.

## 5. How to work: **think first, then one big shot, then follow the winners**

**Phase A: think (no GPU).** Spend most of your effort here. Write `IDEAS.md` with at least **20 concrete techniques**, each with: what it fixes, why it should work, how to measure it, risk, cost. Rank them. Cover both scores:
- *Code score*: better features, better zones, combining shape + colour + texture, smarter thresholds (margins, per-part), template quality (more boards, median instead of mean, per-orientation templates), multi-scale NCC, alignment refinement (ECC / phase correlation / small search), handling the HW-168 variant of the FC-75, etc.
- *Live score*: anything that makes a print under a webcam look like the training photos: white balance from the paper border, CLAHE / gray-world, gamma, deglare, using the card's 4 corners for a perspective warp (homography) before everything, `my_preprocess` crops, multi-frame fusion (average the board crop over frames before judging), confidence gating ("not sure yet" = keep previous lights), size/blur checks that ask the judge to move closer, etc.
- Ideas for the **demo and presentation** too (e.g. `my_draw` showing which part is missing with a box; a confidence bar; a sound with `BUZZ` on NG).

**Phase B: one big shot.** Write **one** script `scratch/big_shot.py` that tries your top ~10 ideas as switchable options in one run (cache what you can: e.g. compute OWLv2 boxes and board crops once, then try every option on the cached crops), under **one** GPU lock. Report a table: option → practice / practice contest-sim / train / train contest-sim.

**Phase C: follow the winners.** Only for ideas that clearly helped. Combine them into candidates in `candidates/<name>/` (`prompts.txt` + `script.py`, self-contained, must run in the official app loop through `evaluate.py`).

## 6. Deliverables (keep updating; Claude reads them)

- `IDEAS.md` (phase A), `REPORT.md` (what you tried, numbers, what to adopt, what to NOT adopt and why), `results.jsonl`.
- `candidates/<name>/` with a 3-line `README.md` each: what changed, numbers, risks.
- **First `REPORT.md` by 22:30 tonight** (Claude packs the team's kit then). Keep improving after that; Claude will check later candidates too.
- Be honest about failures. A clear "this did not help" is worth as much as a win.

Claude will re-run your best candidate on the untouched VisA test split and under contest-sim before anything reaches the team.
