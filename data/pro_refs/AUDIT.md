# Reference data audit (golf)

Generated from `data/pro_refs/golf*.json` and what `sports/golf/metrics.py` measures.
**Provisional** = our estimate, or a lab number applied to a 2D video measurement; shown with a "provisional" tag in the app. "Anchored to" names the paper the centre value came from.
**Cited** = the range is taken directly from the named paper(s), read in full (Dec 2026).
**Calibrated** = the range is the spread of tour pros measured with OUR pipeline (GolfDB, n ≥ 20) on an angle measured at one moment, so camera movement can't bias it.
3D lab studies measure segment angles with markers; our 2D phone numbers are compressed and noisier, so most angle ranges stay provisional until we record our own reference swings.

| Club | Metric | Camera view | Target range | Status |
|---|---|---|---|---|
| driver | `spine_tilt_address` | Down-the-line | 19.0–33.4 degrees | **Calibrated** — GolfDB pros, n=422 (p10–p90) |
| driver | `x_factor` | Face-on | 7.2–19.9 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| driver | `knee_flex_address` | Down-the-line | 9.9–27.0 degrees | **Calibrated** — GolfDB pros, n=421 (p10–p90) |
| driver | `shoulder_arc` | Face-on | 139.8–291.1 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| driver | `hip_arc` | — | 170.0–215.0 degrees | NOT MEASURED — not readable from body keypoints |
| driver | `posture_retention` | Down-the-line | -11.0–6.8 degrees | **Calibrated** — GolfDB pros, n=422 (p10–p90) |
| driver | `early_extension` | Down-the-line | -3.0–5.1 % body height | Provisional — GolfDB pros n=422 (p10–p80 (camera movement inflates the upper tail)) |
| driver | `transition_hand_path` | Down-the-line | -22.0–22.0 % torso | Provisional — GolfDB pros n=399 (p10–p80) |
| driver | `head_movement` | Either | down: 0.0–25.0 / face: 0.0–40.0 % torso | Provisional — GolfDB pros n=1004 (0–p80 per camera view) |
| driver | `tempo_ratio` | Either | 2.5–3.5 :1 | Cited: grober, sinclair |
| driver | `shoulder_turn_top` | Face-on | 25.4–115.0 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| driver | `hip_turn_top` | Face-on | 25.2–112.8 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| driver | `posture_stability` | Down-the-line | 0.0–5.4 degrees | **Calibrated** — GolfDB pros, n=417 (0–p90 (lower is better)) |
| driver | `x_factor_stretch` | Face-on | 14.0–35.0 % | Provisional — anchored to cheetham, meister |
| fairway | `spine_tilt_address` | Down-the-line | 24.8–37.5 degrees | **Calibrated** — GolfDB pros, n=81 (p10–p90) |
| fairway | `x_factor` | Face-on | 7.2–19.9 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| fairway | `knee_flex_address` | Down-the-line | 11.6–28.3 degrees | **Calibrated** — GolfDB pros, n=81 (p10–p90) |
| fairway | `shoulder_arc` | Face-on | 139.8–291.1 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| fairway | `hip_arc` | — | 170.0–215.0 degrees | NOT MEASURED — not readable from body keypoints |
| fairway | `posture_retention` | Down-the-line | -8.6–5.0 degrees | **Calibrated** — GolfDB pros, n=81 (p10–p90) |
| fairway | `early_extension` | Down-the-line | -3.1–4.0 % body height | Provisional — GolfDB pros n=81 (p10–p80) |
| fairway | `transition_hand_path` | Down-the-line | -10.4–20.0 % torso | Provisional — GolfDB pros n=76 (p10–p80) |
| fairway | `head_movement` | Either | down: 0.0–25.0 / face: 0.0–40.0 % torso | Provisional — GolfDB pros n=1004 (0–p80 per camera view) |
| fairway | `tempo_ratio` | Either | 2.5–3.5 :1 | Cited: grober, sinclair |
| fairway | `shoulder_turn_top` | Face-on | 25.4–115.0 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| fairway | `hip_turn_top` | Face-on | 25.2–112.8 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| fairway | `posture_stability` | Down-the-line | 0.0–4.9 degrees | **Calibrated** — GolfDB pros, n=81 (0–p90) |
| fairway | `x_factor_stretch` | Face-on | 14.0–35.0 % | Provisional — anchored to cheetham, meister |
| iron | `spine_tilt_address` | Down-the-line | 27.2–38.9 degrees | **Calibrated** — GolfDB pros, n=77 (p10–p90) |
| iron | `x_factor` | Face-on | 7.2–19.9 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| iron | `knee_flex_address` | Down-the-line | 9.8–29.7 degrees | **Calibrated** — GolfDB pros, n=77 (p10–p90) |
| iron | `shoulder_arc` | Face-on | 139.8–291.1 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| iron | `hip_arc` | — | 170.0–215.0 degrees | NOT MEASURED — not readable from body keypoints |
| iron | `posture_retention` | Down-the-line | -10.5–7.8 degrees | **Calibrated** — GolfDB pros, n=77 (p10–p90) |
| iron | `early_extension` | Down-the-line | -4.1–2.0 % body height | Provisional — GolfDB pros n=77 (p10–p80) |
| iron | `transition_hand_path` | Down-the-line | -18.3–25.3 % torso | Provisional — GolfDB pros n=75 (p10–p80) |
| iron | `head_movement` | Either | down: 0.0–25.0 / face: 0.0–40.0 % torso | Provisional — GolfDB pros n=1004 (0–p80 per camera view) |
| iron | `tempo_ratio` | Either | 2.5–3.5 :1 | Cited: grober, sinclair |
| iron | `shoulder_turn_top` | Face-on | 25.4–115.0 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| iron | `hip_turn_top` | Face-on | 25.2–112.8 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| iron | `posture_stability` | Down-the-line | 0.0–6.9 degrees | **Calibrated** — GolfDB pros, n=77 (0–p90) |
| iron | `x_factor_stretch` | Face-on | 14.0–35.0 % | Provisional — anchored to cheetham, meister |
| iron | `weight_forward_impact` | — | 60.0–85.0 percent | NOT MEASURED — not readable from body keypoints |
| wedge | `spine_tilt_address` | Down-the-line | 32.0–46.0 degrees | Provisional |
| wedge | `x_factor` | Face-on | 7.2–19.9 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| wedge | `knee_flex_address` | Down-the-line | 14.0–28.0 degrees | Provisional |
| wedge | `shoulder_arc` | Face-on | 139.8–291.1 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| wedge | `hip_arc` | — | 170.0–215.0 degrees | NOT MEASURED — not readable from body keypoints |
| wedge | `posture_retention` | Down-the-line | -9.0–1.0 degrees | Provisional — anchored to sinclair |
| wedge | `early_extension` | Down-the-line | -3.0–5.1 % body height | Provisional — driver values borrowed |
| wedge | `transition_hand_path` | Down-the-line | -22.0–22.0 % torso | Provisional — driver values borrowed; low weight |
| wedge | `head_movement` | Either | down: 0.0–25.0 / face: 0.0–40.0 % torso | Provisional — GolfDB pros n=1004 (0–p80 per camera view) |
| wedge | `tempo_ratio` | Either | 2.5–3.5 :1 | Cited: grober, sinclair |
| wedge | `shoulder_turn_top` | Face-on | 25.4–115.0 degrees | Provisional — GolfDB pros n=367 (p10–p90, driver+fairway+iron pooled); low weight |
| wedge | `hip_turn_top` | Face-on | 25.2–112.8 degrees | Provisional — GolfDB pros n=184 (p10–p90, driver+fairway+iron pooled); low weight |
| wedge | `posture_stability` | Down-the-line | 0.0–5.4 degrees | Provisional — driver values borrowed (only 4 wedge swings) |
| wedge | `x_factor_stretch` | Face-on | 14.0–35.0 % | Provisional — anchored to cheetham, meister |
| wedge | `weight_forward_impact` | — | 65.0–88.0 percent | NOT MEASURED — not readable from body keypoints |
| putter | `head_movement` | Either | down: 0.0–25.0 / face: 0.0–40.0 % torso | Provisional — GolfDB pros n=1004 (0–p80 per camera view) |
| putter | `tempo_putt` | Either | 1.7–2.4 :1 | Provisional — anchored to Grober |
| putter | `stroke_ratio` | Face-on | 0.9–1.4 x | Provisional |
| putter | `hip_sway` | Either | 0.0–3.0 % torso | Provisional |
| putter | `arm_triangle` | Either | 0.0–5.0 % change | Provisional |

## Papers read (Dec 2026) and how much to trust them

| Key | Paper | Type | Trust | Used for |
|---|---|---|---|---|
| meister | Meister et al. 2011, J Appl Biomech 27:242 | Peer-reviewed, 10 tour pros, 3D | High (small n, 5-iron, max-effort swings) | Shoulder/hip turn and peak X-factor centres; peak X-factor (not top) tracks speed |
| myers | Myers et al. 2008, J Sports Sci 26:181 | Peer-reviewed, 100 golfers, 3D, driver | High | Separation (not turn size) differs by ball speed: 46/52/62° max; driver X-factor band |
| sinclair | Sinclair et al. 2014, J Athl Enhancement 3:3 | Peer-reviewed (low-tier journal), 35 skilled, 3D 500 Hz | Medium | Club-to-club differences in tilt and knee flex; tilt drops ~4° address→impact; swing times |
| yamamoto | Yamamoto et al. 2023, Front Sports Act Living | Peer-reviewed, 27 golfers, single DTL camera, 2D pose | Medium-high (same method as ours) | Posture stability metric; mean tilt not linked to skill; club loop is individual |
| grober | Grober & Cholewicki, arXiv physics/0611291 | Preprint (physics) | Medium | Tempo 2.5–3.5, mean ~3; backswing 0.7–0.8 s |
| grober_putt | Grober, Resonance in Putting, arXiv 0903.1762 | Preprint (physics model + data) | Medium | Putting tempo ~2:1 |
| martin | Martin, Clark & Keshtmand 2026, arXiv 2611.11515 | Preprint, phone DTL video | Medium (not peer reviewed; their own fault labels) | Early extension scaled by body height; body-only over-the-top signal is moderate |
| cheetham | Cheetham et al., X-Factor Stretch | Company white paper, 30 Hz | Low-medium | X-factor stretch metric (19% vs 13%) |
| hume | Hume et al. 2005, Sports Med 35:429 | Peer-reviewed review | High (background) | Kinematic sequence pelvis→torso→arms→club; lateral weight shift doesn't add clubhead speed. No new numbers used. |
| yar | Yar et al. 2026, Visual Computer 42:621 | Peer-reviewed, 2-camera 3D (DLT) | Medium | Not used for numbers: needs synchronised, calibrated cameras. Supports a future 3D mode if the two videos are filmed at the same time. |

## What changed after reading them
- Irons/wedges now expect MORE forward tilt and knee flex than the driver (old files had it backwards).
- X-factor targets now use peak separation (Myers/Meister); added X-factor stretch.
- Shoulder/hip turn weight lowered for distance: turn size didn't separate ball-speed groups (Myers).
- Added posture stability (ear–hip tilt SD), weighted higher than the spine-tilt value itself (Yamamoto).
- Early extension now scaled by shoulder-to-ankle height, uses frames around impact, and is skipped when the hips are poorly tracked (Martin).
- Tempo range 2.5–3.5 marked cited (Grober, Sinclair).

## Calibration run 1 — 100 GolfDB pro swings (Dec 17, 2026)

Clips: GolfDB `videos_160` (160×160 px, 30 fps files, ~45% slow-mo broadcast footage). Pose via YOLOv8n.

**Phase detection vs hand labels (real-time ms, using each clip's labelled downswing as the clock):**

| Phase | Before | After fixes |
|---|---|---|
| Address | 870 ms median error (0.7 s too early) | ~290 ms |
| Top | 83 ms | 83 ms |
| Impact | 41 ms | 37 ms (71% within 2 frames) |
| Finish | 1,010 ms (1 s too late) | ~290 ms |

Fixes: address = last still frame before the takeaway (was: stillest frame, often seconds earlier); finish = hands slowed to 10% of peak speed (was: stillest frame after impact).

**Slow-motion detection:** a hand-speed check now stops real-time clips being treated as slow-mo (false calls 9 → 1 of 55). Misses on slowed clips rose to ~10 of 45, mostly broadcast clips with replays; the manual frame-rate pick covers those.

**Tempo:** at 30 fps one frame moves the ratio ~0.3–0.4, and per-swing tempo was too scattered to trust. Pro median with our takeaway definition ≈ 2.9 (Grober: ~3.0) — the centre is right, single swings are noisy. Tempo now counts as low priority under 60 fps, and is dropped when the downswing is implausible (< 0.12 s or > 0.8 s).

**Face-on rotation (2D foreshortening) does not match the 3D lab targets:** pros measured X-factor ~11–13°, shoulder turn ~60–75° (lab targets 46–64° and 86–110°). Hip width was often too small to measure on 160 px clips. Shoulder turn, hip turn, X-factor and X-factor stretch are now LOW priority and can't be the headline fix until recalibrated on full-resolution footage. (The user's own "X-factor 10°" is in line with pros measured this way — not a fault.)

**Down-the-line, pros (driver, n≈37):** spine tilt 27.5° (22–33), knee flex 19° (12–26), posture stability 2.6° (1.5–4.5) — all consistent with current targets. Early extension median +2.8% body height and head movement ~20% torso are above the current bands; broadcast camera motion may inflate displacement metrics, so these wait for the full run and our own tripod footage before changing.


## Calibration run 2 — full GolfDB (1,046 clips, Dec 18, 2026)

1,045 measured, 1 rejected. Phase timing held up at scale (impact 62% within 2 frames, top 47%). Slow-mo auto-detect matched the labelled downswing length on 87% of clips; 36 real-time clips (of ~630) were wrongly treated as slow-mo, mostly broadcast clips with replays.

Ranges set from pros where n ≥ 20 (driver, fairway, iron; wedge had only 4–10 clips, so wedge stays provisional):
- **Calibrated (angles at one moment):** spine tilt at address (driver 26°, fairway 30°, iron 33° — same club order as Sinclair 2014), knee flex (~19° all clubs), posture held (median −3° driver, matches Sinclair's −4°), posture stability (median 2.7°).
- **Provisional, re-centred (displacements — broadcast camera movement inflates the tail, so range = p10–p80):** early extension (pros median +2.0% driver, −0.3% iron; the old +1.8% limit flagged most pros), head movement (pros 17% torso down-the-line, 24% face-on — now separate ranges per view; old 0–15 flagged most pros).
- **Low weight:** transition hand path (pros spread −22 to +34; doesn't separate swings in 2D); face-on rotation (shoulder/hip turn, X-factor, arc) re-centred on pooled pro values (X-factor median 12°, p10–p90 7–20°) but too noisy on 160 px clips to weight.
- **Tempo:** not set from GolfDB — down-the-line read ~0.8 lower than face-on (takeaway is harder to see when the hands move toward the camera) and slow-mo broadcast clips change speed mid-swing. Keeps the Grober 2.5–3.5 range, low weight under 60 fps.

## Next steps
1. Record reference swings (both views, each club) and set the provisional bands from our own 2D numbers, especially posture stability, early extension and X-factor stretch.
2. Multi-swing sessions: Grober and Yamamoto both found swing-to-swing repeatability separates skill — compare several swings once uploads support it.
3. Kinematic sequence (hips peak before shoulders) needs higher frame rate or the sensor rig; 30 fps gives only ~8 downswing frames.
4. Remove or replace `weight_forward_impact` (needs a pressure plate).
