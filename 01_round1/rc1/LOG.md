# rc1 (release candidate 1) — 6 Dec 2026

Base: `submit_v9` (md5 9a5a0c06 / prompts b315a62e). Prompts are unchanged. The submission rules hold: imports are cv2/math/numpy only, no file names in the code, and my_filter still returns the original OWLv2 boxes and scores.

## Goal (Master T)
- dev should rise and hold5 should beat 0.676. train may drop.
- Open bench only once.

## Changes from v9 (7 lines, all numbers)
| Item | v9 | rc1 | Reason | Evidence (train5 / dev5) |
|---|---|---|---|---|
| metal_nut_color lower size bound | 0.01 | 0.004 | small paint spots exist | dev +0.007, train unchanged |
| min_child_ratio when splitting a big scratch box | 0.25–0.50 | 0.50 | split only when the children are nearly as confident as the parent | dev scratch +0.074, train scratch −0.066 (compromise) |
| THRESHOLD bent | 0.19 | 0.17 | the right bent box was rank 1 but got cut, on both train rotations and dev | both rose a little |
| THRESHOLD broken_large | 0.19 | 0.2185 | middle of the plateau in the scan | train +0.013 |
| THRESHOLD contamination | 0.33 | 0.231 | scan; 0.20 gives the same result (plateau) | dev +0.039 |
| THRESHOLD print | 0.66 | 0.462 | scan; 0.40 gives the same result (plateau) | dev +0.014 |
| THRESHOLD scratch | 0.07 | 0.0595 | scan peak, between neighbours | dev +0.011, train +0.002 |

Tried and rejected:
- Turning the scratch split off entirely: train dropped too much.
- bent at 0.15: more false positives on dev.
- Easing the bent penalty when a scratch box overlaps: no effect.
- **Lowering the scratch size bound to 0.010/0.005/0.002**: dev got worse at every value.

## Tools
- `ev.py`: train5 + dev5 only. Hold pictures are removed before my_filter runs.
- `cand_cache/`: OWLv2 candidates for the v9 prompts, so workers do not load the 6.8 GB GPU cache.
- `trace.py`: shows where in the filter a box was dropped (refuses hold pictures).
- `exp.py` + `var*.py`: patch variants.
- `scan_th.py` / `scan_th.jsonl`: threshold scan at ×0.70–1.30 for every class.
- `hold_once.py`: the single bench run.

## Single bench result (`bench_rc1.json`, 6 Dec ~21:05)
| Set | r0 | r90 | r180 | r270 | mirror | mean of 5 | v9 |
|---|---|---|---|---|---|---|---|
| train | 0.9824 | 0.8736 | 0.8879 | 0.8832 | 0.9248 | 0.9104 | 0.9119 |
| dev | 0.9211 | 0.9243 | 0.8811 | 0.9271 | 0.8848 | **0.9077** | 0.8718 |
| hold | 0.6763 | 0.6154 | 0.6760 | 0.7067 | 0.6509 | **0.6651** | 0.6639 |
| bench (dev+hold) | 0.8096 | 0.7843 | 0.7998 | 0.8305 | 0.7774 | 0.8003 | 0.7820 |

**Missed target:** hold5 rose by only 0.001 (0.6639 to 0.6651) and did not reach 0.676.
- Hold per class is equal to v9 in 9 of 11 classes. Only bent rose (0.908 to 0.923); scratch fell 0.003.
- Hold is weak in classes that rc1 did not touch: hazelnut_crack 0.000, bottle_broken_large 0.360, hazelnut_hole 0.413, bottle_broken_small 0.485.
- dev was weak in other classes (scratch, contamination, color), which are the ones rc1 fixed. dev gains therefore do not transfer to hold, the same pattern as v4 to v9.


## Round 2 (6 Dec, Master T: work on broken_large / broken_small / hole, then run siit bench again)
On train5 + dev5 these three classes had almost no errors left, so I checked the margins of the cutoffs instead. A cutoff that train/dev pictures pass only barely will drop new pictures easily.

| Item | Before | rc1 now | Margin found on train+dev | Result on train5 / dev5 |
|---|---|---|---|---|
| NORMAL_GATE_BOTTLE | 28.0 | 24.0 | the lowest broken_small picture scores 28.3 | no change |
| rim_score cutoff for broken_large (x0.30) | 40.0 | 32.0 | the lowest broken_large picture scores 40.4 | no change |
| p_box cutoff for broken_small (x0.25) | 25.0 | 22.0 | the lowest answer box scores 27.9 | no change |
| hole: prefer the larger OWLv2 box that contains the kept one (score ≥ 0.90×) | – | added | the answer box includes the crack tail | dev +0.0036, train unchanged; 0.80/0.95 give the same result |

Tried and rejected:
- NORMAL_GATE_HAZELNUT 18/17: train −0.009, dev −0.002, more false positives on good pictures.
- Swapping broken_large/small labels by size: train broken_small −0.014.

### siit bench, run 2 (`bench_rc1_run2.json`)
| Set | r0 | r90 | r180 | r270 | mirror | mean of 5 |
|---|---|---|---|---|---|---|
| train | 0.9824 | 0.8736 | 0.8879 | 0.8832 | 0.9248 | 0.9104 |
| dev | 0.9211 | 0.9243 | 0.8811 | 0.9271 | 0.9030 | **0.9113** |
| hold | 0.6763 | 0.6154 | 0.6760 | 0.7067 | 0.6509 | **0.6651** |
| bench | 0.8096 | 0.7843 | 0.7998 | 0.8305 | 0.7895 | 0.8027 |

hold is exactly the same as run 1. Widening the margins did not bring back any hold picture. The hold misses in these three classes are therefore not caused by the cutoffs checked here.
