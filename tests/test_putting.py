"""Putting on synthetic face-on practice clips: the golfer bends down to put a ball down, sets
up, makes a small waggle, putts, then bends down for the next ball. The putt finder has to
pick the putt, not the (much faster) bend or the waggle."""
import numpy as np

from core.multiswing import analyse_swings, find_swings
from core.pose_extractor import KP, PoseFrame
from sports.golf.metrics import ANALYZER, putt_hand_track

FPS = 60.0


def _frame(i, hand_dx, bend=0.0, stuck_wrist=False):
    """Face-on pose. hand_dx = hands left/right of address (px); bend 0..1 = bending down to
    the ball (head and hands drop toward the floor)."""
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    hx, hy = 320.0, 400.0
    k[KP["left_hip"]] = [hx - 50, hy, .9]; k[KP["right_hip"]] = [hx + 50, hy, .9]
    sy = 250 + 160 * bend
    k[KP["left_shoulder"]] = [hx - 70, sy, .9]; k[KP["right_shoulder"]] = [hx + 70, sy, .9]
    k[KP["nose"]] = [hx, 215 + 220 * bend, .9]
    wx, wy = hx + hand_dx, 420 + 200 * bend
    k[KP["left_wrist"]] = [wx - 6, wy, .9]; k[KP["right_wrist"]] = [wx + 6, wy, .9]
    if stuck_wrist:          # pose model leaves one wrist on the hip, with a lower confidence
        k[KP["left_wrist"]] = [hx - 40, hy + 10, .6]
    k[KP["left_elbow"]] = [hx - 60, (sy + wy) / 2, .9]; k[KP["right_elbow"]] = [hx + 60, (sy + wy) / 2, .9]
    for side, dx in (("left", -45), ("right", 45)):
        k[KP[f"{side}_knee"]] = [hx + dx, 500, .9]; k[KP[f"{side}_ankle"]] = [hx + dx, 600, .9]
    return PoseFrame(i, i * 1000 / FPS, k, (0, 0, 640, 640), .9)


def _practice_clip(n_putts=2, back_s=0.6, fwd_s=0.25, stuck=False):
    """Returns (frames, impact frame of each putt)."""
    plan = []                                   # (hand_dx, bend, stuck) per frame
    impacts = []
    s = lambda t: int(round(t * FPS))
    for _ in range(n_putts):
        plan += [(0, b, False) for b in np.r_[np.linspace(0, 1, s(.5)), np.linspace(1, 0, s(.5))]]   # put a ball down
        plan += [(0, 0, False)] * s(1.2)                                                         # settle
        plan += [(-12 * np.sin(np.pi * u), 0, False) for u in np.linspace(0, 1, s(.4))]          # small waggle
        plan += [(0, 0, False)] * s(0.8)
        plan += [(-40 * u, 0, stuck) for u in np.linspace(0, 1, s(back_s))]                     # backstroke
        fwd = [(-40 + 90 * u, 0, stuck) for u in np.linspace(0, 1, s(fwd_s * 90 / 40))]          # through to +50
        impacts.append(len(plan) + int(round(len(fwd) * 40 / 90)))
        plan += fwd
        plan += [(50, 0, False)] * s(0.6)                                                        # hold the finish
        plan += [(50 - 50 * u, 0, False) for u in np.linspace(0, 1, s(.5))]                     # back to the ball
        plan += [(0, 0, False)] * s(0.5)
    plan += [(0, b, False) for b in np.linspace(0, 1, s(.5))]
    return [_frame(i, dx, b, st) for i, (dx, b, st) in enumerate(plan)], impacts


def test_finds_each_putt_not_the_bend_or_the_waggle():
    frames, impacts = _practice_clip()
    swings = find_swings(frames, ANALYZER, club="putter")
    assert len(swings) == 2
    for s, imp in zip(swings, impacts):
        ph = s["phases"]
        assert ph["address"] < ph["top_of_backswing"] < ph["impact"] <= ph["finish"]
        assert abs(ph["impact"] - imp) <= 4                      # within ~70 ms at 60 fps


def test_putt_tempo_from_the_found_stroke():
    frames, _ = _practice_clip(back_s=0.6, fwd_s=0.25)
    swings = find_swings(frames, ANALYZER, club="putter")
    result, _ = analyse_swings(frames, ANALYZER, swings, club="putter", view="face_on")
    tempo = next(m.value for m in result.metrics if m.key == "tempo_putt")
    assert 1.8 <= tempo <= 3.2                                 # true back : forward = 0.6 : 0.25 = 2.4
    head = next(m.value for m in result.metrics if m.key == "head_movement")
    assert head < 3.0                                          # the head doesn't move in this clip


def test_hand_track_follows_the_moving_wrist_when_one_sticks():
    frames, _ = _practice_clip(n_putts=1, stuck=True)
    track = putt_hand_track(frames)
    xs = track[:, 0]
    assert np.nanmin(xs) < 320 - 30                            # the backstroke is still seen (-40 px)
    swings = find_swings(frames, ANALYZER, club="putter")
    assert len(swings) == 1
