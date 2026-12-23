# Swing sensor pod — v0.1 (first draft)

One sealed sensor pod that twist-locks onto a golf-club adapter or a bat-knob adapter.
Parametric OpenSCAD model: `swing_pod.scad`. Everything marked MEASURE / VERIFY in the
file is a placeholder until you have calipers on the real club, bat and parts.

## Parts (order list)

| Qty | Part | Notes |
|---|---|---|
| 1 | Seeed Studio XIAO ESP32-S3 (plain, not "Sense") | Wi-Fi + Bluetooth, LiPo charging, 8 MB flash for ~100+ swings |
| 1 | Adafruit ISM330DHCX breakout (±16 g, ±4000°/s) | **Primary** — rotation won't clip, needed for clubhead speed |
| 1 | Adafruit LSM6DSO32 breakout (±32 g, ±2000°/s) | Second sensor to swap in and compare (impact headroom); same 1.0" x 0.7" size — VERIFY |
| 1–2 | LiPo 3.7 V, ~150 mAh, no larger than 25 x 20 x 4 mm | e.g. "402025" size |
| 2 | 5 mm high-brightness **amber or red** LED + 100–150 Ω resistors | sync flash, faces the camera. Not white: a white LED needs ~3 V, so from a 3.3 V pin it would be dim |
| 2 | 6 x 6 mm tact switch, tall stem (≥ 5 mm) | record button through the lid |
| 2 | Mini slide switch (~8.6 mm body, SS12D00 style) | power cut between battery and board |
| 4 | M2 x 4 self-tapping screws | sensor breakout to the floor standoffs |
| 2+2 | M3 x 16 screws + M3 nuts | bat cup halves |
| 2 | M3 x 4 set screws | backs up the twist-lock |
| 1 | Mini hose clamp, ~20–32 mm range | golf sleeve (sleeve OD ≈ 29 mm at a 24 mm grip) |
| — | 28–30 AWG silicone wire, heat-shrink, Kapton tape, PETG filament | |

## Measure before printing
- Golf: grip diameter at the butt end (`grip_d`), and how far you can slide a sleeve on (`grip_depth`).
- Bat: knob diameter (`knob_d`), knob thickness (`knob_t`), handle diameter just above the knob (`handle_d`).
- When parts arrive: board outlines, sensor mounting-hole spacing, battery size, USB-C height above the floor.

## Checked in the model
- Pod slides in only at one angle (lugs at 0/115/235°); at 60/115/240° it is blocked.
- Turns 35° counter-clockwise (looking at the lid) with clearance; once turned it cannot pull out; the wrong direction is blocked.
- Same results for the golf and bat adapters.
- Weights (PETG, typical walls/infill, estimates): pod ≈ 8 g + electronics ≈ 9 g → **≈ 17 g**; golf sleeve ≈ 7 g + clamp; bat cup ≈ 17 g.

## Printing (PETG)
- 0.2 mm layers, 4 walls (the lugs and channels take the load), 30–40 % infill.
- Pod body: print upside down (open side on the bed) so the boss and lugs need no supports.
- Golf adapter: sleeve opening on the bed, socket up.
- Bat cup: two copies of `bat_half`, each flat on its split face.
- Print one test pod + golf adapter first and check the twist-lock feel before anything else.

## Export
`openscad -D 'part="pod_body"' -o pod_body.stl swing_pod.scad` (also `pod_lid`, `golf_adapter`, `bat_half`).
