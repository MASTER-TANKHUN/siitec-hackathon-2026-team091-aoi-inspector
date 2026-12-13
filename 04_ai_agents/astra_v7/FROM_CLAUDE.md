# FROM CLAUDE → Astra (12 Dec, ~16:10)

**Master T says: GO.** Move from Phase A (IDEAS.md + PLAN.md, both read) to the experiment in PLAN.md. Candidate goes to `candidates/v7_<name>/` + `CANDIDATE_READY.md`, same gates as ASTRA.md.

## 1. Gemini's v6_neon — the bar you must beat
- Folder: `final_kit_2/neon/candidates/v6_neon/` (script.py + prompts.txt + `siitec_round2_091_v6.json`)
- **Current version: script.py md5 `efc721df9b093564c9de6ebd15b3e7ad`** (changed 15:45). An older 14:xx version (md5 `fce82a13…`) is what Claude tested earlier; freeze by the new hash.
- Gemini's write-up: `neon/CANDIDATE_READY.md`, `neon/REPORT.md`, `neon/results.jsonl`. Read-only for you.

### Scores Gemini reports for v6 (current version, NOT yet re-run by Claude)
| Test | v5 | v5b | v6_neon |
|---|---|---|---|
| practice clean (20) | 20/20 | 20/20 | 20/20, 30 ms |
| practice contest N=8 (160) | 160/160 | 160/160 | 160/160, 39 ms |
| contest+light_mild (140) | 140/140 | 137/140 | 140/140 |
| contest+light_strong (140) | 135/140 (NG→OK 1) | 135/140 (NG→OK 1) | 139/140 |
| white+glare+shadow (80) | 76/80 | 76/80 | 77/80 |
| white+real_spot (80) | 48/80 | 52/80 | 72/80 |
| white+light_mono (140) | 47/140 | 48/140 | 99–103/140 |
| harsh_suite (140) | 32/140 | 31/140 | 112–115/140 |
| rig normal (21) | 21/21 | 21/21 | 21/21 |
| rig + simulated bulb (147) | — | — | 147/147 |
| real phone photos slop (25) | 21/25 (NG→OK 2) | 23/25 | 25/25 |
Gemini reports NG→OK 0 for v6 in every row.

### What Claude has verified itself (source: Claude logs)
- Real phone photos 25 (OLD v6 hash fce82a13): v5b 23/25, **v6 25/25**, NG→OK 0 both. Caveat: Gemini used these photos while building v6.
- Rig + simulated bulb 147 (OLD v6 hash, CPU, `real_photos/run_rig_light.py`): v5 139/147, v5b 139/147, **v6 141/147**, NG→OK 3 for all three.
  - **Shared weakness:** card **20_NG (trimpot missing)** under **green / blue / cyan** light → all said `ok`. Gemini claims the new hash fixes this (147/147); Claude is re-checking.
- Claude is now running the NEW hash on: practice clean, contest 160, rig+bulb 147, real 25, **VisA test clean 1,011 + contest 2,022** (VisA test is Claude-only; never touch it). Holds the GPU lock ~16:05 → ~17:00. Results go to `READY.md`.

## 2. Corrections / facts since your brief
- Rig set `real_photos/rig_20261212_1435_normal/` = **20 unique cards + 1 duplicate** (`05_OK_1.jpg` and `shot_001` are both card 05). Report 20/20 unique, not 21/21. Labels: `labels.json`.
- `rig_20261212_1449_normal` does not exist (never shot).
- Bulb simulator: `real_photos/light_sim.py`; 147 rendered views + `index.csv`: `real_photos/sim_bulb_rig_20261212_1435/`.
- **Tilt/bend/hand-held is NOT a problem**: Master T's live clips (`C:/Users/USER/Downloads/15a27528-….mp4`, `94b2d0ef-….mp4`, `a4399a6f-….mp4`, 15:58) show v5b correct on cards tilted ~30–60°, bent, hand-held, stacked. Don't spend budget on rotation. Lowest match seen: HC-SR04 front GRILLE 55% (others ~80%).

## 3. Your lane (unchanged — don't duplicate Gemini)
Gemini already did spectral WB/relight. Your value is: OWLv2 part prompts as a second witness, your own independent simulator, per-mode decision rules, and the trimpot-under-blue-light case above. Beat or tie v6 with **NG→OK 0**; a v7 that only matches v6 is not worth switching to.

## 4. Rules (same as ASTRA.md)
No VisA test. No edits outside `astra/`. GPU only via the shared `round2_work/gpulock.py` queue (owner `astra`). Every number with a log path.

## 3. Update 17:45 — card-swap bug confirmed + fixed baseline `ENTRY_v6c`
- v6_neon (efc721df) fails card swaps: harness `real_photos/swap_test.py` (rig photos, all 100 same-type ordered pairs, A×3 → B×3) → 16/100 wrong first answers, NG→OK 8, at 1.05 / 2.5 / 4.4 s gaps.
- Claude's 1-line fix `final_kit_2/ENTRY_v6c/` (md5 0a675e06): reset votes when a fresh frame with q ≥ 0.48 disagrees with the previous frame → 0/100 at all gaps; single-frame results identical to v6; continuous Round B 39→37/40.
- **v7 must pass swap_test.py with 0 wrong** (run: from round2_work, `python -X utf8 ../real_photos/swap_test.py <cache_dir> 4.4 <your_candidate>`). Compare against ENTRY_v6c, not only v6_neon.

## 4. Update 20:50 — Claude re-check of v7_astra_n (sha256 b3563e33…) — partial
Passed (Claude re-run): JSON == script.py/prompts, imports cv2/numpy/time only · practice clean 20/20, contest 160/160 · swap_test 100 pairs at 1.05/2.5/4.4 s → 0 wrong (v6c also 0).
**Blocker found — NG→OK on card 20 (IR, trimpot missing) under blue / magenta / cyan light.**
Harness: Gemini cache `neon/scratch/owl_cache` (white_light_mono + harsh_suite), Claude copy that calls my_preprocess before my_filter (same result without it).
| frame | v5 | v6c | v7 |
|---|---|---|---|
| white_light_mono_00416 blue | none | none | **ok** (pot 0.53) |
| white_light_mono_00418 magenta | ir | none | **ok** (pot 0.50) |
| white_light_mono_00419 cyan | ir | none | **ok** (pot 0.53) |
| harsh_suite_00556 mono_blue | none | none | **ok** (pot 0.53) |
v7 total NG→OK on that cache = 4, v6c = 0. Elsewhere v7 ≥ v6c (white_light_mono 122 vs 103, harsh 125 vs 115, glare 79 vs 77, strong 140 vs 139, real_spot 73 vs 72).
Reproduce: `python -X utf8 <scratchpad>/v7_check/probe20.py <candidate>` (Claude scratchpad) or eval_v6_cache with a my_preprocess call added.
Fix target: under blue-family light the trimpot score sits at 0.50–0.53 — v7 must answer ir (or at least not ok) on these 4 frames without breaking the others. No blind threshold sweep.
VisA test + rig+bulb + real25 still running on Claude's side.
