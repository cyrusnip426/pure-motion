# Clubhead tracking: research prototype (Dec 2026)

Not used by the app yet. Goal: club **path** and **angle of attack** at impact from down-the-line
slow motion, so curve can be estimated (face-to-path) alongside the measured ball start line.

## Method
1. `clubpath.head_track`: clubhead = biggest blob that differs from a still background (before the
   downswing) **and** is moving in the current frame; small blobs and the thin shaft are removed with an
   opening; the head is followed frame to frame with a speed gate.
2. `arc3d.fit`: the head is modelled as moving on a circle in a tilted plane (the swing plane) around
   contact. Camera pitch comes from the horizon (hitting-mat vanishing point), metric scale from the
   ball's pixel size (42.7 mm). Fitted with robust least squares; path and attack are read off the
   circle's tangent at contact.

On synthetic swings the fit recovers path and attack within 0.5°.

## Results on real footage (iPhone 240 fps, range 2026-12-20)

| Swing | Ball start vs range | Path | Attack | Head speed | Fit |
|---|---|---|---|---|---|
| Driver 1 | +12.8° | +2.6° | +3.7° | 33 m/s | 3.9 px, 13/13 points |
| Driver 3 | +10.3° | +6.2° | +14.0° | 23 m/s | 7.1 px (rough) |
| Driver 4 | +13.7° | +1.8° | +4.7° | 35 m/s | 2.6 px, 18/18 points |
| Irons | | fail | | | head not detected after impact |

Driver: start line ~12° right with a path ~2° right means the face was ~10° open to the path, i.e. a
slice, which matches the player's real ball flight. Not yet checked against a launch monitor.

## Why irons fail / next step
After impact a 7-iron head is a small grey blur against grass and the blob filter loses it; "lowest
moving part" picks up the legs instead. Next: use the wrist keypoints from the pose model to find the
shaft line each frame and take its far end as the head.

Run (from the project root): `python research/clubhead/arc3d.py` (expects the range clips in
`../range_2026-12-20/`).
