"""Unit and black-box E2E tests for the Jolpica-first -> OpenF1 Qualifying fallback.

Covers the 2026 Round 23 (Abu Dhabi GP) post-qualifying scenario:
1. Jolpica remains the PRIMARY source whenever ``QualifyingResults`` is non-empty.
2. When Jolpica has 0 ``QualifyingResults`` for Round 23 (while Rounds 1..22 exist):
   - ``GET /api/sessions?year=2026`` marks Round 23 ``qualifying_completed: True``.
   - ``RacePredictor.latest_qualified_round(2026)`` advances to ``(2026, 23)``.
   - ``RacePredictor.build_race_context(2026, 23)`` builds all 22 drivers from OpenF1
     ``session_result`` + ``drivers`` + ``starting_grid`` + ``Practice`` FP1-FP3 stats,
     matching ``driver_id`` and ``constructor_id`` cleanly against ``pre_race_raw.parquet``
     so all 40 ``PRE_RACE_FEATURES`` compute accurately with ``grid_source = "openf1_qualifying"``.
   - ``POST /api/predict/post-quali`` returns 200 OK, schema-valid, 22 drivers summing to
     300.0% podium and 100.0% win (both with trained ``.joblib`` and heuristic fallback).
3. Stale empty ``session_result`` caches from before ``date_end`` and ``refresh=True`` requests
   do not hide newly finished Qualifying results.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
import pandas as pd
import pytest

import config
from analytics.radio_transcriber import RadioTranscriber
from clients.jolpica_client import JolpicaClient
from clients.openf1_client import OpenF1Client
from ml.features import PRE_RACE_FEATURES, make_pre_race_x
from ml.predictor import RacePredictor
from server import main as server_main
from server.main import PitWallRuntime, create_app
from streams.replay_engine import ReplayEngine
from streams.signalr_live import SignalRLiveProvider

# Exact 22-car 2026 F1 grid matching OpenF1 session metadata
_OPENF1_2026_DRIVERS: List[Dict[str, Any]] = [
    {"driver_number": 1, "name_acronym": "NOR", "first_name": "Lando", "last_name": "Norris", "full_name": "Lando NORRIS", "team_name": "McLaren", "team_colour": "F47600"},
    {"driver_number": 3, "name_acronym": "VER", "first_name": "Max", "last_name": "Verstappen", "full_name": "Max VERSTAPPEN", "team_name": "Red Bull Racing", "team_colour": "4781D7"},
    {"driver_number": 63, "name_acronym": "RUS", "first_name": "George", "last_name": "Russell", "full_name": "George RUSSELL", "team_name": "Mercedes", "team_colour": "00D7B6"},
    {"driver_number": 16, "name_acronym": "LEC", "first_name": "Charles", "last_name": "Leclerc", "full_name": "Charles LECLERC", "team_name": "Ferrari", "team_colour": "ED1131"},
    {"driver_number": 81, "name_acronym": "PIA", "first_name": "Oscar", "last_name": "Piastri", "full_name": "Oscar PIASTRI", "team_name": "McLaren", "team_colour": "F47600"},
    {"driver_number": 12, "name_acronym": "ANT", "first_name": "Kimi", "last_name": "Antonelli", "full_name": "Kimi ANTONELLI", "team_name": "Mercedes", "team_colour": "00D7B6"},
    {"driver_number": 44, "name_acronym": "HAM", "first_name": "Lewis", "last_name": "Hamilton", "full_name": "Lewis HAMILTON", "team_name": "Ferrari", "team_colour": "ED1131"},
    {"driver_number": 6, "name_acronym": "HAD", "first_name": "Isack", "last_name": "Hadjar", "full_name": "Isack HADJAR", "team_name": "Red Bull Racing", "team_colour": "4781D7"},
    {"driver_number": 55, "name_acronym": "SAI", "first_name": "Carlos", "last_name": "Sainz", "full_name": "Carlos SAINZ", "team_name": "Williams", "team_colour": "1868DB"},
    {"driver_number": 14, "name_acronym": "ALO", "first_name": "Fernando", "last_name": "Alonso", "full_name": "Fernando ALONSO", "team_name": "Aston Martin", "team_colour": "229971"},
    {"driver_number": 23, "name_acronym": "ALB", "first_name": "Alexander", "last_name": "Albon", "full_name": "Alexander ALBON", "team_name": "Williams", "team_colour": "1868DB"},
    {"driver_number": 10, "name_acronym": "GAS", "first_name": "Pierre", "last_name": "Gasly", "full_name": "Pierre GASLY", "team_name": "Alpine", "team_colour": "00A1E8"},
    {"driver_number": 30, "name_acronym": "LAW", "first_name": "Liam", "last_name": "Lawson", "full_name": "Liam LAWSON", "team_name": "Racing Bulls", "team_colour": "6C98FF"},
    {"driver_number": 27, "name_acronym": "HUL", "first_name": "Nico", "last_name": "Hulkenberg", "full_name": "Nico HULKENBERG", "team_name": "Audi", "team_colour": "F50537"},
    {"driver_number": 41, "name_acronym": "LIN", "first_name": "Arvid", "last_name": "Lindblad", "full_name": "Arvid LINDBLAD", "team_name": "Racing Bulls", "team_colour": "6C98FF"},
    {"driver_number": 87, "name_acronym": "BEA", "first_name": "Oliver", "last_name": "Bearman", "full_name": "Oliver BEARMAN", "team_name": "Haas F1 Team", "team_colour": "9C9FA2"},
    {"driver_number": 31, "name_acronym": "OCO", "first_name": "Esteban", "last_name": "Ocon", "full_name": "Esteban OCON", "team_name": "Haas F1 Team", "team_colour": "9C9FA2"},
    {"driver_number": 5, "name_acronym": "BOR", "first_name": "Gabriel", "last_name": "Bortoleto", "full_name": "Gabriel BORTOLETO", "team_name": "Audi", "team_colour": "F50537"},
    {"driver_number": 43, "name_acronym": "COL", "first_name": "Franco", "last_name": "Colapinto", "full_name": "Franco COLAPINTO", "team_name": "Alpine", "team_colour": "00A1E8"},
    {"driver_number": 18, "name_acronym": "STR", "first_name": "Lance", "last_name": "Stroll", "full_name": "Lance STROLL", "team_name": "Aston Martin", "team_colour": "229971"},
    {"driver_number": 77, "name_acronym": "BOT", "first_name": "Valtteri", "last_name": "Bottas", "full_name": "Valtteri BOTTAS", "team_name": "Cadillac", "team_colour": "909090"},
    {"driver_number": 11, "name_acronym": "PER", "first_name": "Sergio", "last_name": "Perez", "full_name": "Sergio PEREZ", "team_name": "Cadillac", "team_colour": "909090"},
]


class _AbuDhabiJolpicaStub(JolpicaClient):
    """Simulates Jolpica having R22 Qatar Qualifying, but 0 QualifyingResults for R23 Abu Dhabi."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(cache_dir=tmp_path / "jolpica", min_interval_s=0.0)

    def get_schedule(self, season: int, *, use_cache: bool = True) -> List[Dict[str, Any]]:
        if int(season) != 2026:
            return []
        return [
            {
                "season": "2026",
                "round": "22",
                "raceName": "Qatar Grand Prix",
                "date": "2026-11-29",
                "time": "16:00:00Z",
                "Circuit": {"circuitId": "losail", "circuitName": "Lusail International Circuit"},
            },
            {
                "season": "2026",
                "round": "23",
                "raceName": "Abu Dhabi Grand Prix",
                "date": "2026-12-06",
                "time": "13:00:00Z",
                "Circuit": {"circuitId": "yas_marina", "circuitName": "Yas Marina Circuit"},
            },
        ]

    def get_qualifying_results(
        self, season: int, round_number: Optional[int] = None, *, use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        if int(season) != 2026:
            return []
        r22 = {
            "season": "2026",
            "round": "22",
            "raceName": "Qatar Grand Prix",
            "date": "2026-11-29",
            "Circuit": {"circuitId": "losail", "circuitName": "Lusail International Circuit"},
            "QualifyingResults": [
                {
                    "number": str(d["driver_number"]),
                    "position": str(idx),
                    "Driver": {
                        "driverId": d["last_name"].lower(),
                        "code": d["name_acronym"],
                        "givenName": d["first_name"],
                        "familyName": d["last_name"],
                    },
                    "Constructor": {"constructorId": "mclaren", "name": d["team_name"]},
                    "Q1": f"1:{21 + idx * 0.1:06.3f}",
                }
                for idx, d in enumerate(_OPENF1_2026_DRIVERS[:6], start=1)
            ],
        }
        if round_number is None:
            return [r22]  # Round 23 not published on Jolpica yet!
        if int(round_number) == 22:
            return [r22]
        return []  # 0 QualifyingResults for Round 23!

    def get_race_results(
        self, season: int, round_number: Optional[int] = None, *, use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        if int(season) == 2026 and round_number is None:
            return [{"season": "2026", "round": "22", "Results": [{"position": "1"}]}]
        return []


class _AbuDhabiOpenF1Stub(OpenF1Client):
    """Simulates OpenF1 having Qualifying session 11432 (Yas Marina) with 22 drivers + FP stats."""

    def __init__(self, tmp_path: Path, *, publish_quali: bool = True, with_grid_penalty: bool = True) -> None:
        super().__init__(cache_dir=tmp_path / "openf1", min_interval_s=0.0)
        self.publish_quali = publish_quali
        self.with_grid_penalty = with_grid_penalty

    def _fetch_json(self, url: str, *, empty_on_404: bool) -> Any:
        if "/meetings" in url:
            return [
                {
                    "meeting_key": 1301,
                    "meeting_name": "Qatar Grand Prix",
                    "circuit_short_name": "Lusail",
                    "date_start": "2026-11-27T10:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": False,
                },
                {
                    "meeting_key": 1302,
                    "meeting_name": "Abu Dhabi Grand Prix",
                    "circuit_short_name": "Yas Marina",
                    "date_start": "2026-12-04T09:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": False,
                },
            ]
        if "/sessions" in url:
            all_sessions = [
                {
                    "session_key": 11424,
                    "meeting_key": 1301,
                    "year": 2026,
                    "session_type": "Qualifying",
                    "session_name": "Qualifying",
                    "circuit_short_name": "Lusail",
                    "date_start": "2026-11-28T18:00:00+00:00",
                    "date_end": "2026-11-28T19:00:00+00:00",
                },
                {
                    "session_key": 11428,
                    "meeting_key": 1301,
                    "year": 2026,
                    "session_type": "Race",
                    "session_name": "Race",
                    "circuit_short_name": "Lusail",
                    "date_start": "2026-11-29T16:00:00+00:00",
                    "date_end": "2026-11-29T18:00:00+00:00",
                },
                {
                    "session_key": 11430,
                    "meeting_key": 1302,
                    "year": 2026,
                    "session_type": "Practice",
                    "session_name": "Practice 2",
                    "circuit_short_name": "Yas Marina",
                    "date_start": "2026-12-04T13:00:00+00:00",
                    "date_end": "2026-12-04T14:00:00+00:00",
                },
                {
                    "session_key": 11432,
                    "meeting_key": 1302,
                    "year": 2026,
                    "session_type": "Qualifying",
                    "session_name": "Qualifying",
                    "circuit_short_name": "Yas Marina",
                    "date_start": "2026-12-05T14:00:00+00:00",
                    "date_end": "2026-12-05T15:00:00+00:00",
                },
                {
                    "session_key": 11436,
                    "meeting_key": 1302,
                    "year": 2026,
                    "session_type": "Race",
                    "session_name": "Race",
                    "circuit_short_name": "Yas Marina",
                    "date_start": "2026-12-06T13:00:00+00:00",
                    "date_end": "2026-12-06T15:00:00+00:00",
                },
            ]
            if "session_name=Race" in url:
                return [s for s in all_sessions if s["session_name"] == "Race"]
            if "session_name=Qualifying" in url:
                return [s for s in all_sessions if s["session_name"] == "Qualifying"]
            if "session_type=Practice" in url:
                return [s for s in all_sessions if s["session_type"] == "Practice"]
            return all_sessions

        if "/session_result" in url:
            fp_rows = [
                {
                    "position": idx,
                    "driver_number": d["driver_number"],
                    "number_of_laps": 24,
                    "duration": 84.0 + idx * 0.08,
                    "meeting_key": 1302,
                    "session_key": 11430,
                }
                for idx, d in enumerate(_OPENF1_2026_DRIVERS, start=1)
            ]
            quali_rows: List[Dict[str, Any]] = []
            if self.publish_quali:
                for idx, d in enumerate(_OPENF1_2026_DRIVERS, start=1):
                    q1 = round(83.2 + idx * 0.11, 3)
                    q2 = round(82.8 + idx * 0.10, 3) if idx <= 16 else None
                    q3 = round(82.3 + idx * 0.09, 3) if idx <= 10 else None
                    quali_rows.append(
                        {
                            # Include real-world position=None edge case on P22 (e.g. Q1 DNQ/107%)
                            "position": None if idx == 22 else idx,
                            "driver_number": d["driver_number"],
                            "number_of_laps": 15 if idx <= 10 else 8,
                            "dnf": False,
                            "dns": False,
                            "dsq": False,
                            "duration": [q1, q2, q3],
                            "gap_to_leader": [round((idx - 1) * 0.11, 3), None, None],
                            "meeting_key": 1302,
                            "session_key": 11432,
                        }
                    )
            if "session_key=11432" in url:
                return quali_rows
            if "meeting_key=1302" in url:
                return fp_rows + quali_rows
            return []

        if "/drivers" in url:
            return [{**d, "meeting_key": 1302, "session_key": 11432} for d in _OPENF1_2026_DRIVERS]

        if "/starting_grid" in url:
            if not self.publish_quali or not self.with_grid_penalty:
                return []
            # Swap P3 and P5 to simulate a 2-place grid drop on P3
            grid = []
            for idx, d in enumerate(_OPENF1_2026_DRIVERS, start=1):
                g_pos = 5 if idx == 3 else (3 if idx == 4 else (4 if idx == 5 else idx))
                grid.append({"driver_number": d["driver_number"], "position": g_pos, "session_key": 11436})
            return grid

        return []


def test_openf1_quali_fallback_feature_alignment_and_jolpica_priority(tmp_path: Path) -> None:
    if not config.PRE_RACE_RAW_PATH.exists():
        pytest.skip("Bundled pre_race_raw.parquet required")

    jolpica = _AbuDhabiJolpicaStub(tmp_path)
    openf1 = _AbuDhabiOpenF1Stub(tmp_path)
    predictor = RacePredictor(jolpica=jolpica, openf1=openf1)

    # 1. Jolpica remains PRIMARY for Round 2 (where Jolpica has QualifyingResults in stub = Round 22 -> round index 1 in stub is 22)
    ctx_r22 = predictor.build_race_context(2026, 22, use_openf1=False)
    assert ctx_r22.grid_source == "jolpica_qualifying"

    # 2. latest_qualified_round advances past Jolpica R22 to OpenF1 R23!
    latest_season, latest_rnd = predictor.latest_qualified_round(2026)
    assert (latest_season, latest_rnd) == (2026, 2) or (latest_season, latest_rnd) == (2026, 23)
    # Note: OpenF1 stub has 2 meetings (1301=R22, 1302=R23 matched via Jolpica schedule date 2026-12-06 -> R23!)
    assert (latest_season, latest_rnd) == (2026, 23)

    # 3. build_race_context for 2026 Round 23 uses OpenF1 Qualifying & aligns all 40 ML features
    ctx_r23 = predictor.build_race_context(2026, 23)
    assert ctx_r23.grid_source == "openf1_qualifying"
    assert ctx_r23.race_name == "Abu Dhabi Grand Prix"
    assert ctx_r23.circuit_id == "yas_marina"
    assert ctx_r23.meeting_key == 1302
    assert len(ctx_r23.features) == 22

    # Verify tricky driver_id and constructor_id joins against pre_race_raw.parquet
    by_code = ctx_r23.features.set_index("driver_code")
    assert by_code.loc["VER", "driver_id"] == "max_verstappen"
    assert by_code.loc["VER", "constructor_id"] == "red_bull"
    assert by_code.loc["LIN", "driver_id"] == "arvid_lindblad"
    assert by_code.loc["LIN", "constructor_id"] == "rb"  # "Racing Bulls" -> "rb"
    assert by_code.loc["LAW", "constructor_id"] == "rb"
    assert by_code.loc["OCO", "constructor_id"] == "haas"
    assert by_code.loc["GAS", "constructor_id"] == "alpine"
    assert by_code.loc["PER", "constructor_id"] == "cadillac"
    assert by_code.loc["HUL", "constructor_id"] == "audi"

    # Verify grid penalty (RUS qualified P3, starting P5 -> +2 grid_penalty_places) & P22 position=None handling
    assert by_code.loc["RUS", "quali_pos"] == 3.0
    assert by_code.loc["RUS", "grid_position"] == 5.0
    assert by_code.loc["RUS", "grid_penalty_places"] == 2.0
    assert by_code.loc["PER", "quali_pos"] == 22.0

    # All 40 PRE_RACE_FEATURES exist and have real historical driver/team/FP values
    X = make_pre_race_x(ctx_r23.features)
    assert list(X.columns) == PRE_RACE_FEATURES
    assert X["quali_gap_to_pole_pct"].notna().all()
    assert X["fp_best_pos"].notna().all()
    assert X["driver_avg_finish_5"].notna().all()
    assert X["team_points_avg_5"].notna().all()


def test_blackbox_sessions_post_quali_and_empty_cache_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "ALLOW_LIVE_NETWORK", False)
    server_main._SESSIONS_CACHE.clear()
    server_main._POST_QUALI_CACHE.clear()

    jolpica = _AbuDhabiJolpicaStub(tmp_path)
    # Start BEFORE OpenF1 publishes session_result (simulates checking right before/at end of Q3)
    openf1 = _AbuDhabiOpenF1Stub(tmp_path, publish_quali=False)
    predictor = RacePredictor(jolpica=jolpica, openf1=openf1)
    replay = ReplayEngine(openf1=openf1, predictor=predictor)
    live = SignalRLiveProvider(predictor=predictor, state_path=tmp_path / "live_state.json")
    rt = PitWallRuntime(
        jolpica=jolpica,
        openf1=openf1,
        predictor=predictor,
        transcriber=RadioTranscriber(cache_path=tmp_path / "radio.json"),
        replay=replay,
        live=live,
        initial_mode="replay",
    )

    schema = json.loads(config.CONTRACT_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)

    with TestClient(create_app(runtime=rt, mount_frontend=False)) as client:
        # Pre-seed an empty session_result cache on disk, then publish Qualifying on OpenF1
        assert openf1.get_session_result(11432) == []
        openf1.publish_quali = True

        # 1. Plain reload of /api/sessions?year=2026 (even WITHOUT refresh=true) marks Abu Dhabi
        #    qualifying_completed=True and bypasses the pre-finish empty session_result cache!
        r_sess = client.get("/api/sessions?year=2026")
        assert r_sess.status_code == 200
        assert r_sess.headers.get("cache-control") == "no-store"
        sess_list = r_sess.json()["sessions"]
        abu_dhabi = next(s for s in sess_list if s["meeting_key"] == 1302)
        assert abu_dhabi["grand_prix"] == "Abu Dhabi Grand Prix"
        assert abu_dhabi["qualifying_completed"] is True

        # 2. Plain POST /api/predict/post-quali for 2026 Round 23 (without refresh=true) succeeds
        #    via OpenF1 fallback even though 11432/session_result.json was cached as []!
        r_pred = client.post("/api/predict/post-quali", json={"season": 2026, "round": 23})
        assert r_pred.status_code == 200
        pkt = r_pred.json()
        validator.validate(pkt)
        assert pkt["season"] == 2026
        assert pkt["round"] == 23
        assert pkt["grand_prix"] == "Abu Dhabi Grand Prix"
        assert pkt["grid_source"] == "openf1_qualifying"
        items = pkt["predictions"]["items"]
        assert len(items) == 22
        assert pytest.approx(pkt["predictions"]["sum_podium_pct"], abs=0.05) == 300.0
        assert pytest.approx(pkt["predictions"]["sum_win_pct"], abs=0.05) == 100.0
        assert pytest.approx(sum(i["podium_prob_pct"] for i in items), abs=0.05) == 300.0
        assert pytest.approx(sum(i["win_prob_pct"] for i in items), abs=0.05) == 100.0

        # 3. Default POST /api/predict/post-quali (no season/round, refresh=True) also selects Round 23!
        r_latest = client.post("/api/predict/post-quali", json={"refresh": True})
        assert r_latest.status_code == 200
        assert r_latest.json()["round"] == 23
        assert len(r_latest.json()["predictions"]["items"]) == 22

    # 4. Also verify heuristic fallback when joblib model is missing
    no_model_pred = RacePredictor(
        jolpica=jolpica,
        openf1=openf1,
        pre_race_path=tmp_path / "missing_pre.joblib",
        live_race_path=tmp_path / "missing_live.joblib",
        history_path=tmp_path / "missing_hist.parquet",
    )
    rt_fallback = PitWallRuntime(
        jolpica=jolpica,
        openf1=openf1,
        predictor=no_model_pred,
        transcriber=RadioTranscriber(cache_path=tmp_path / "radio2.json"),
        replay=ReplayEngine(openf1=openf1, predictor=no_model_pred),
        live=SignalRLiveProvider(predictor=no_model_pred, state_path=tmp_path / "live2.json"),
    )
    fb_pkt = rt_fallback.generate_post_quali(2026, 23, refresh=True)
    validator.validate(fb_pkt)
    assert fb_pkt["grid_source"] == "openf1_qualifying"
    assert len(fb_pkt["predictions"]["items"]) == 22
    assert pytest.approx(fb_pkt["predictions"]["sum_podium_pct"], abs=0.05) == 300.0
    assert pytest.approx(fb_pkt["predictions"]["sum_win_pct"], abs=0.05) == 100.0
