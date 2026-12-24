"""Accounts, privacy, history, shot tags (FastAPI test client, throwaway database)."""
import json

import pytest
from fastapi.testclient import TestClient

import api.main as M
import api.accounts as A


@pytest.fixture
def client():
    return TestClient(M.app)


def signup(c, email="a@test.co", pw="password1"):
    r = c.post("/api/auth/signup", json={"email": email, "password": pw, "name": "A"})
    assert r.status_code == 200
    return r.json()["id"]


def test_signup_login_logout(client):
    signup(client)
    assert client.get("/api/auth/me").json()["user"]["email"] == "a@test.co"
    assert client.post("/api/auth/signup", json={"email": "A@test.co", "password": "whatever12"}).status_code == 409
    other = TestClient(M.app)
    assert other.post("/api/auth/login", json={"email": "a@test.co", "password": "nope-nope"}).status_code == 401
    assert other.post("/api/auth/login", json={"email": "A@TEST.CO", "password": "password1"}).status_code == 200
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").json()["user"] is None


def test_validation(client):
    assert client.post("/api/auth/signup", json={"email": "bad", "password": "password1"}).status_code == 400
    assert client.post("/api/auth/signup", json={"email": "b@test.co", "password": "short"}).status_code == 400


def test_passwords_are_hashed(client, tmp_path):
    signup(client)
    with A._db() as con:
        h = con.execute("SELECT pw_hash FROM users").fetchone()[0]
    assert h.startswith("scrypt$") and "password1" not in h


def _report():
    return {"sport": "golf", "club_type": "driver", "goal": "full", "score": 80, "view": "down_the_line",
            "metrics": [{"key": "early_extension", "label": "Early Extension", "unit": "% body height", "value": 6.0,
                         "pro_range": [-3, 5.1], "pro_avg": 2.0, "higher_is_better": False, "priority": "high",
                         "score": 70, "view": "down_the_line", "shape": "fault_high"}],
            "videos": [{"view": "down_the_line", "swings": [
                {"n": i, "values": {"early_extension": v}} for i, v in ((1, 2.0), (2, 2.5), (3, 1.5), (4, 8.0), (5, 9.0), (6, 7.5))]}]}


def test_history_is_private(client):
    uid = signup(client)
    A.save_analysis("job1", uid, _report())
    assert len(client.get("/api/history").json()["items"]) == 1
    stranger = TestClient(M.app)
    signup(stranger, "b@test.co")
    assert stranger.get("/api/history/job1").status_code == 404
    assert stranger.put("/api/history/job1/tags", json={"swing": 1, "contact": "flush"}).status_code == 404
    assert TestClient(M.app).get("/api/history").status_code == 401


def test_shot_tags_and_insights(client):
    uid = signup(client)
    A.save_analysis("job1", uid, _report())
    for n, ct in ((1, "flush"), (2, "flush"), (3, "flush"), (4, "thin"), (5, "fat"), (6, "topped")):
        assert client.put("/api/history/job1/tags", json={"video": "down_the_line", "swing": n,
                                                          "contact": ct, "shape": "straight"}).status_code == 200
    assert client.put("/api/history/job1/tags", json={"swing": 1, "contact": "great"}).status_code == 400
    ins = client.get("/api/insights?club=driver").json()
    ee = next(m for m in ins["metrics"] if m["key"] == "early_extension")
    assert ee["n_good"] == 3 and ee["n_other"] == 3 and ee["effect"] > 0.8


def test_drills_and_demo(client):
    d = client.get("/api/drills/golf").json()
    assert len(d["drills"]) >= 10
    for s in ("golf", "baseball", "softball"):
        assert client.get(f"/api/demo/{s}").status_code == 200


def _ball_report(seed):
    """A down-the-line driver session where more early extension goes with starting further right."""
    import random
    rnd = random.Random(seed)
    swings = []
    for n in range(1, 7):
        ee = rnd.uniform(0, 10)
        swings.append({"n": n, "values": {"early_extension": ee, "spine_tilt_address": rnd.uniform(25, 35)},
                       "ball": {"found": True, "start_deg": 5 + 0.8 * ee, "vs_stock_deg": 0.8 * ee - 4 + rnd.gauss(0, .3),
                                "launch_deg": 10 + rnd.gauss(0, 1)}})
    rep = _report()
    rep["videos"] = [{"view": "down_the_line", "swings": swings,
                      "ball_flight": {"available": True, "launch_median": 10.0}}]
    rep["metrics"].append({"key": "spine_tilt_address", "label": "Spine Tilt", "unit": "degrees", "value": 30,
                           "pro_range": [19, 33], "priority": "medium", "view": "down_the_line", "shape": "style"})
    return rep


def test_ball_links_find_what_moves_the_ball(client):
    uid = signup(client)
    A.save_analysis("s1", uid, _ball_report(1))
    A.save_analysis("s2", uid, _ball_report(2))
    ins = client.get("/api/insights?club=driver").json()
    assert ins["ball"]["swings"] == 12
    top = ins["ball"]["links"][0]
    assert top["key"] == "early_extension" and top["what"] == "start"
    assert top["r"] > 0.9 and top["per_sd_deg"] > 0          # more early extension -> further right


def test_practice_plan_flow(client):
    uid = signup(client)
    A.save_analysis("s1", uid, _ball_report(1))
    A.save_analysis("s2", uid, _ball_report(2))
    r = client.get("/api/plan?club=driver").json()
    assert r["plan"] is None
    top = r["candidates"][0]
    # early extension is too high, has a drill, and goes with the ball starting right
    assert top["metric"] == "early_extension" and top["direction"] == "lower" and top["source"] == "ball"
    assert top["drills"] and top["target"] == 5.1
    p = client.post("/api/plan", json={"club": "driver", "metric": "early_extension"}).json()["plan"]
    assert p["baseline"] == 6.0 and p["checks"] == []
    assert client.put(f"/api/plan/{p['id']}/log", json={"slot": 1, "done": True}).status_code == 200
    assert client.put(f"/api/plan/{p['id']}/log", json={"slot": 9, "done": True}).status_code == 400
    # a session after the plan started counts as a check
    later = _ball_report(3); later["metrics"][0]["value"] = 5.0
    A.save_analysis("s3", uid, later)
    p = client.get("/api/plan?club=driver").json()["plan"]
    assert p["log"] == {"1": p["log"]["1"]} or 1 in p["log"]
    assert len(p["checks"]) == 1 and p["reached"] and p["progress"] > 1
    # other users can't touch it
    other = TestClient(M.app); signup(other, "z@test.co")
    assert other.put(f"/api/plan/{p['id']}/log", json={"slot": 2, "done": True}).status_code == 404
    assert client.post(f"/api/plan/{p['id']}/end", json={"status": "done"}).status_code == 200
    assert client.get("/api/plan?club=driver").json()["plan"] is None


def test_plan_rejects_metric_that_is_not_an_option(client):
    uid = signup(client)
    A.save_analysis("s1", uid, _report())
    assert client.post("/api/plan", json={"club": "driver", "metric": "spine_tilt_address"}).status_code == 400


def test_plan_offers_the_clubface_when_it_causes_the_curve(client):
    uid = signup(client)
    rep = _report()
    rep["metrics"][0]["value"] = 4.0           # early extension in range: nothing else to fix
    rep["videos"] = [{"view": "down_the_line", "swings": [],
                      "ball_flight": {"available": True, "right_handed": True,
                                      "club": {"swings": 2, "path_deg": 2.2, "attack_deg": 4.2, "face_to_path": 10.8,
                                               "face_deg": 13.0, "curve": "slice", "path_word": "in-to-out",
                                               "face_word": "open to the path"}}}]
    A.save_analysis("s1", uid, rep)
    c = client.get("/api/plan?club=driver").json()["candidates"]
    top = c[0]
    assert top["metric"] == "face_to_path" and top["direction"] == "lower" and top["target"] == 2.0
    assert {d["id"] for d in top["drills"]} & {"toe_up", "grip_check", "start_gate"}
    p = client.post("/api/plan", json={"club": "driver", "metric": "face_to_path"}).json()["plan"]
    assert p["baseline"] == 10.8
