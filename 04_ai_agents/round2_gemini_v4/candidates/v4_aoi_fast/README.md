# v4_aoi_fast (Fast / No-Persp A/B Candidate)
- **What changed**: Identical to `v4_aoi_full` except `USE_PERSP = False` (omits 4-corner card homography). Useful if Claude wants a direct A/B check of homography on VisA `test` or wants slightly lower CPU latency.
- **Numbers**: `practice 1 0` **20/20 (100.0%)** · `practice 8 1.0 7` **160/160 (100.0%, NG 96/96)** · cached `train_clean` **100.0%** · cached `train_aug` **99.6%** · `prac_harsh` **154/160 (96.2%)** · idle CPU `my_filter` **29.1 ms/frame** (-4.8 ms vs `v4_aoi_full`).
- **Risks**: Loses **-7.5% to -10.0%** vs `v4_aoi_full` under extreme handheld webcam perspective tilt (`tilt = 0.085–0.110`, 4×–5.5× `aug.py`). Recommend `v4_aoi_full` as primary unless `test` shows any unexpected persp regression.
