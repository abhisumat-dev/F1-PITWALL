"""Build the 2018-2026 training datasets from Jolpica-F1 and OpenF1.

Two datasets are produced (both written to ``backend/data/``):

``pre_race_raw.parquet``
    One row per driver per Grand Prix (2018-2026, Jolpica): grid, qualifying
    times, constructor, finishing position, points, status and labels.

``in_race_raw.parquet``
    One row per driver per lap snapshot (2023-2026, OpenF1): position, gaps,
    pace, tyre stint, pit stops and track status at the moment the race
    leader completes each lap, labelled with whether the driver went on to
    win.  OpenF1 history starts in 2023, which bounds this dataset.

Everything downloaded is cached on disk by the API clients, so re-running is
cheap and the in-race build is incremental (already processed races are
skipped unless ``--force`` is given).

Usage (from the ``backend/`` directory)::

    python -m ml.ingest_history                    # 2018..current season
    python -m ml.ingest_history --skip-in-race     # Jolpica only (fast)
    python -m ml.ingest_history --start-season 2020 --end-season 2025
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import unicodedata

import numpy as np
import pandas as pd

import config
from clients.jolpica_client import JolpicaClient, JolpicaError, parse_lap_time
from clients.openf1_client import OpenF1Client, OpenF1Error, parse_iso_datetime
from ml.features import (
    IN_RACE_RAW_COLUMNS,
    RAW_PRE_RACE_COLUMNS,
    to_epoch_seconds,
    track_state_timeline,
)

LOGGER = logging.getLogger(__name__)

SNAPSHOT_COLUMNS: List[str] = list(IN_RACE_RAW_COLUMNS)


# --------------------------------------------------------------------------- #
# Small parsing helpers
# --------------------------------------------------------------------------- #
def _int_or_none(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        if isinstance(value, float) and np.isnan(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else number


def is_classified_status(status: Optional[str]) -> bool:
    """True when a Jolpica result status means the driver finished the race."""
    text = (status or "").strip()
    return text == "Finished" or text == "Lapped" or bool(re.match(r"^\+\d+\s+Laps?$", text))


def _parse_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------------- #
# Pre-race dataset (Jolpica)
# --------------------------------------------------------------------------- #
def _make_row(
    base: Mapping[str, Any],
    driver: Mapping[str, Any],
    constructor: Mapping[str, Any],
    number: Any,
    result: Optional[Mapping[str, Any]],
    quali: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    row: Dict[str, Any] = dict(base)
    family = str(driver.get("familyName") or "")
    row["driver_id"] = driver.get("driverId")
    row["driver_code"] = driver.get("code") or family[:3].upper()
    row["driver_number"] = _int_or_none(number) or _int_or_none(driver.get("permanentNumber"))
    row["driver_name"] = f"{driver.get('givenName', '')} {family}".strip()
    row["constructor_id"] = constructor.get("constructorId")
    row["constructor_name"] = constructor.get("name")

    q1 = q2 = q3 = None
    quali_position: Optional[int] = None
    if quali:
        q1 = parse_lap_time(quali.get("Q1"))
        q2 = parse_lap_time(quali.get("Q2"))
        q3 = parse_lap_time(quali.get("Q3"))
        quali_position = _int_or_none(quali.get("position"))
    times = [t for t in (q1, q2, q3) if t is not None]
    row["quali_position"] = quali_position
    row["q1_s"], row["q2_s"], row["q3_s"] = q1, q2, q3
    row["quali_best_s"] = min(times) if times else None

    if result is not None:
        status = str(result.get("status") or "")
        finish = _int_or_none(result.get("position"))
        row["grid"] = _int_or_none(result.get("grid"))
        row["finish_position"] = finish
        row["position_text"] = result.get("positionText")
        row["status"] = status
        row["points"] = _float_or_none(result.get("points"))
        row["laps_completed"] = _int_or_none(result.get("laps"))
        is_podium = 1 if finish is not None and finish <= 3 else 0
        row["won"] = 1 if finish == 1 else 0
        row["podium"] = is_podium
        row["is_podium"] = is_podium
        row["dnf"] = 0 if is_classified_status(status) else 1
        row["completed"] = True
    else:
        # Race not run yet: the starting grid is the qualifying order.
        row["grid"] = quali_position
        row["finish_position"] = None
        row["position_text"] = None
        row["status"] = None
        row["points"] = None
        row["laps_completed"] = None
        row["won"] = None
        row["podium"] = None
        row["is_podium"] = None
        row["dnf"] = None
        row["completed"] = False
    return row


def build_race_rows(
    race_meta: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    qualifying: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge one race's qualifying and result lists into driver rows."""
    circuit = race_meta.get("Circuit") or {}
    base = {
        "season": int(race_meta["season"]),
        "round": int(race_meta["round"]),
        "race_name": race_meta.get("raceName"),
        "circuit_id": circuit.get("circuitId"),
        "circuit_name": circuit.get("circuitName"),
        "race_date": race_meta.get("date"),
    }
    quali_by_driver = {
        (q.get("Driver") or {}).get("driverId"): q for q in (qualifying or [])
    }
    rows: List[Dict[str, Any]] = []
    if results:
        for result in results:
            driver = result.get("Driver") or {}
            quali = quali_by_driver.get(driver.get("driverId"))
            rows.append(
                _make_row(
                    base,
                    driver,
                    result.get("Constructor") or {},
                    result.get("number"),
                    result,
                    quali,
                )
            )
    else:
        for quali in qualifying or []:
            rows.append(
                _make_row(
                    base,
                    quali.get("Driver") or {},
                    quali.get("Constructor") or {},
                    quali.get("number"),
                    None,
                    quali,
                )
            )
    return rows


def _call_maybe_uncached(fn: Any, *args: Any, use_cache: bool = True, **kwargs: Any) -> Any:
    """Forward ``use_cache=False`` when supported while staying compatible with minimal test stubs."""
    if use_cache:
        return fn(*args, **kwargs)
    try:
        return fn(*args, use_cache=False, **kwargs)
    except TypeError:
        return fn(*args, **kwargs)


def fetch_race_rows(
    jolpica: JolpicaClient,
    season: int,
    round_number: int,
    *,
    openf1: Optional[OpenF1Client] = None,
    history: Optional[pd.DataFrame] = None,
    use_cache: bool = True,
) -> List[Dict[str, Any]]:
    """Driver rows for one race (Jolpica primary, OpenF1 Qualifying fallback when empty)."""
    # The three Jolpica lookups are independent: overlap their network latency.
    from concurrent.futures import ThreadPoolExecutor

    meta: Optional[Mapping[str, Any]] = None
    results_races: List[Dict[str, Any]] = []
    quali_races: List[Dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_meta = pool.submit(jolpica.get_race, season, round_number)
            f_res = pool.submit(
                _call_maybe_uncached, jolpica.get_race_results, season, round_number, use_cache=use_cache
            )
            f_q = pool.submit(
                _call_maybe_uncached, jolpica.get_qualifying_results, season, round_number, use_cache=use_cache
            )
            meta, results_races, quali_races = f_meta.result(), f_res.result(), f_q.result()
    except JolpicaError as exc:
        if openf1 is None:
            raise
        LOGGER.warning("Jolpica lookup failed for %s R%s (%s); trying OpenF1 fallback", season, round_number, exc)

    if meta is None:
        meta = (results_races or quali_races or [None])[0]

    results = results_races[0].get("Results", []) if results_races else []
    qualifying = quali_races[0].get("QualifyingResults", []) if quali_races else []
    if meta is not None and (results or qualifying):
        return build_race_rows(meta, results, qualifying)

    if openf1 is not None:
        fallback = fetch_openf1_qualifying_race_data(
            openf1,
            season,
            round_number,
            race_meta=meta,
            history=history,
            use_cache=use_cache,
        )
        if fallback is not None and fallback.rows:
            return fallback.rows
    return []


def build_pre_race_dataset(
    jolpica: JolpicaClient,
    start_season: int,
    end_season: int,
    include_incomplete: bool = False,
) -> pd.DataFrame:
    """Driver-race table for ``start_season..end_season`` from Jolpica."""
    rows: List[Dict[str, Any]] = []
    for season in range(int(start_season), int(end_season) + 1):
        try:
            schedule = {int(r["round"]): r for r in jolpica.get_schedule(season)}
            result_races = {int(r["round"]): r for r in jolpica.get_race_results(season)}
            quali_races = {int(r["round"]): r for r in jolpica.get_qualifying_results(season)}
        except JolpicaError as exc:
            LOGGER.warning("Skipping season %s: %s", season, exc)
            continue
        season_rows = 0
        for round_number in sorted(set(schedule) | set(result_races)):
            result_race = result_races.get(round_number)
            results = result_race.get("Results", []) if result_race else []
            if not results and not include_incomplete:
                continue
            meta = schedule.get(round_number) or result_race
            if meta is None:
                continue
            qualifying = (quali_races.get(round_number) or {}).get("QualifyingResults", [])
            built = build_race_rows(meta, results, qualifying)
            rows.extend(built)
            season_rows += len(built)
        LOGGER.info("Season %s: %s driver-race rows", season, season_rows)
    return pd.DataFrame(rows, columns=RAW_PRE_RACE_COLUMNS)


# --------------------------------------------------------------------------- #
# OpenF1 <-> Jolpica race matching
# --------------------------------------------------------------------------- #
def match_session_to_race_date(
    sessions: Sequence[Mapping[str, Any]],
    race_date: Any,
    used: Optional[Set[int]] = None,
    tolerance_days: int = 1,
) -> Optional[Mapping[str, Any]]:
    """Pick the OpenF1 race session closest to a Jolpica race date.

    A one day tolerance covers races that start after midnight UTC (for
    example Las Vegas), where Jolpica lists the local date.
    """
    target = _parse_date(race_date)
    if target is None:
        return None
    best: Optional[Mapping[str, Any]] = None
    best_gap: Optional[int] = None
    for session in sessions:
        key = _int_or_none(session.get("session_key"))
        if used is not None and key in used:
            continue
        start = _parse_date(session.get("date_start"))
        if start is None:
            continue
        gap = abs((start - target).days)
        if gap <= tolerance_days and (best_gap is None or gap < best_gap):
            best, best_gap = session, gap
    return best


_OPENF1_TEAM_TO_CONSTRUCTOR_ID: Dict[str, str] = {
    "red bull racing": "red_bull",
    "oracle red bull racing": "red_bull",
    "red bull": "red_bull",
    "mclaren": "mclaren",
    "ferrari": "ferrari",
    "scuderia ferrari": "ferrari",
    "mercedes": "mercedes",
    "aston martin": "aston_martin",
    "alpine": "alpine",
    "alpine f1 team": "alpine",
    "bwt alpine f1 team": "alpine",
    "williams": "williams",
    "haas": "haas",
    "haas f1 team": "haas",
    "moneygram haas f1 team": "haas",
    "racing bulls": "rb",
    "rb": "rb",
    "rb f1 team": "rb",
    "visa cash app rb": "rb",
    "visa cash app racing bulls": "rb",
    "alphatauri": "alphatauri",
    "scuderia alphatauri": "alphatauri",
    "audi": "audi",
    "kick sauber": "sauber",
    "stake f1 team kick sauber": "sauber",
    "sauber": "sauber",
    "alfa romeo": "alfa",
    "cadillac": "cadillac",
    "cadillac f1 team": "cadillac",
}

_CIRCUIT_SLUG_TO_JOLPICA_ID: Dict[str, str] = {
    "lusail": "losail",
    "monte_carlo": "monaco",
    "las_vegas": "vegas",
    "mexico_city": "rodriguez",
    "austin": "americas",
    "montreal": "villeneuve",
    "barcelona": "catalunya",
    "spielberg": "red_bull_ring",
    "melbourne": "albert_park",
    "sakhir": "bahrain",
}


@dataclass
class OpenF1QualifyingRace:
    """Normalized pre-race driver rows built from OpenF1 Qualifying fallback."""

    rows: List[Dict[str, Any]]
    meeting_key: Optional[int] = None
    session_key: Optional[int] = None
    quali_session_key: Optional[int] = None
    rotation_deg: Optional[float] = None
    team_colours: Dict[int, str] = field(default_factory=dict)
    grid_source: str = "openf1_qualifying"


def _ascii_slug(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _safe_iso_utc(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return parse_iso_datetime(value)
    except (ValueError, TypeError):
        return None


def _clean_hex_colour(value: Any) -> Optional[str]:
    if not value:
        return None
    cleaned = str(value).strip().lstrip("#").upper()
    if len(cleaned) == 6 and all(ch in "0123456789ABCDEF" for ch in cleaned):
        return cleaned
    return None


def _format_openf1_driver_name(drv_meta: Mapping[str, Any], fallback: str) -> str:
    first = str(drv_meta.get("first_name") or "").strip()
    last = str(drv_meta.get("last_name") or "").strip()
    if first or last:
        return f"{first} {last}".strip()
    raw = str(drv_meta.get("full_name") or "").strip()
    if raw:
        parts = [tok.title() if tok.isupper() and len(tok) > 1 else tok for tok in raw.split()]
        return " ".join(parts)
    return fallback


def _parse_quali_durations(
    raw_duration: Any,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Extract ``(q1_s, q2_s, q3_s, quali_best_s)`` from OpenF1 ``session_result.duration``."""
    def _lap_val(item: Any) -> Optional[float]:
        parsed = parse_lap_time(item)
        if parsed is None or not np.isfinite(parsed) or parsed <= 10.0:
            return None
        return float(parsed)

    q1 = q2 = q3 = None
    if isinstance(raw_duration, (list, tuple)):
        if len(raw_duration) > 0:
            q1 = _lap_val(raw_duration[0])
        if len(raw_duration) > 1:
            q2 = _lap_val(raw_duration[1])
        if len(raw_duration) > 2:
            q3 = _lap_val(raw_duration[2])
    else:
        q1 = _lap_val(raw_duration)
    valid = [t for t in (q1, q2, q3) if t is not None]
    return q1, q2, q3, (min(valid) if valid else None)


def _canonical_constructor_id(
    team_name: Optional[str],
    history: Optional[pd.DataFrame],
    fallback_cid: Optional[str] = None,
) -> str:
    norm = re.sub(r"\s+", " ", str(team_name or "").strip().lower())
    mapped: Optional[str] = None
    if norm:
        mapped = _OPENF1_TEAM_TO_CONSTRUCTOR_ID.get(norm)
        if mapped is None:
            for needle, cid in (
                ("racing bulls", "rb"),
                ("red bull", "red_bull"),
                ("aston martin", "aston_martin"),
                ("mclaren", "mclaren"),
                ("ferrari", "ferrari"),
                ("mercedes", "mercedes"),
                ("williams", "williams"),
                ("haas", "haas"),
                ("alpine", "alpine"),
                ("cadillac", "cadillac"),
                ("audi", "audi"),
                ("sauber", "sauber"),
                ("alphatauri", "alphatauri"),
                ("alfa romeo", "alfa"),
            ):
                if needle in norm:
                    mapped = cid
                    break

    slug = _ascii_slug(team_name)
    if history is not None and not history.empty and "constructor_id" in history.columns:
        known_cids = {str(x) for x in history["constructor_id"].dropna().unique()}
        if mapped and mapped in known_cids:
            return mapped
        if slug and slug in known_cids:
            return slug
        if norm and "constructor_name" in history.columns:
            match = history[history["constructor_name"].astype(str).str.strip().str.lower() == norm]
            if not match.empty and pd.notna(match["constructor_id"].iloc[-1]):
                return str(match["constructor_id"].iloc[-1])

    if mapped:
        return mapped
    if fallback_cid:
        return fallback_cid
    return slug or "unknown_team"


def resolve_openf1_driver_and_team(
    driver_number: int,
    drv_meta: Mapping[str, Any],
    season: int,
    history: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Match an OpenF1 driver entry cleanly against ``pre_race_raw`` history."""
    acronym = str(drv_meta.get("name_acronym") or drv_meta.get("code") or "").strip().upper()
    last_slug = _ascii_slug(drv_meta.get("last_name"))
    hist_row: Optional[pd.Series] = None

    if history is not None and not history.empty:
        ordered = history.sort_values(["season", "round"], kind="mergesort")
        same_season = ordered[ordered["season"] == int(season)]
        num_col = pd.to_numeric(ordered["driver_number"], errors="coerce")
        same_num_col = pd.to_numeric(same_season["driver_number"], errors="coerce")

        if acronym and not same_season.empty:
            hit = same_season[same_season["driver_code"].astype(str).str.upper() == acronym]
            if not hit.empty:
                hist_row = hit.iloc[-1]
        if hist_row is None and not same_season.empty:
            hit = same_season[same_num_col == int(driver_number)]
            if not hit.empty:
                hist_row = hit.iloc[-1]
        if hist_row is None and acronym:
            hit = ordered[ordered["driver_code"].astype(str).str.upper() == acronym]
            if not hit.empty:
                if last_slug:
                    by_last = hit[
                        hit["driver_id"].astype(str).str.lower().str.contains(last_slug, regex=False)
                    ]
                    if not by_last.empty:
                        hit = by_last
                hist_row = hit.iloc[-1]
        if hist_row is None and last_slug:
            hit = ordered[ordered["driver_id"].astype(str).str.lower() == last_slug]
            if not hit.empty:
                hist_row = hit.iloc[-1]
        if hist_row is None and not acronym:
            hit = ordered[num_col == int(driver_number)]
            if not hit.empty:
                hist_row = hit.iloc[-1]

    if not acronym:
        if hist_row is not None and pd.notna(hist_row.get("driver_code")):
            acronym = str(hist_row["driver_code"]).strip().upper()
        elif last_slug:
            acronym = last_slug[:3].upper()
        else:
            acronym = f"D{int(driver_number):02d}"

    if hist_row is not None and pd.notna(hist_row.get("driver_id")):
        driver_id = str(hist_row["driver_id"])
    else:
        driver_id = last_slug or _ascii_slug(drv_meta.get("full_name")) or acronym.lower()

    hist_name = (
        str(hist_row["driver_name"]).strip()
        if hist_row is not None and pd.notna(hist_row.get("driver_name"))
        else ""
    )
    formatted_openf1_name = _format_openf1_driver_name(drv_meta, acronym)
    driver_name = hist_name if len(hist_name) > 3 else formatted_openf1_name

    raw_team_name = str(drv_meta.get("team_name") or "").strip()
    hist_cid = (
        str(hist_row["constructor_id"])
        if hist_row is not None and pd.notna(hist_row.get("constructor_id"))
        else None
    )
    hist_cname = (
        str(hist_row["constructor_name"]).strip()
        if hist_row is not None and pd.notna(hist_row.get("constructor_name"))
        else ""
    )
    constructor_id = _canonical_constructor_id(raw_team_name, history, fallback_cid=hist_cid)
    constructor_name = raw_team_name or hist_cname or "Unknown Team"

    return {
        "driver_id": driver_id,
        "driver_code": acronym,
        "driver_number": int(driver_number),
        "driver_name": driver_name,
        "constructor_id": constructor_id,
        "constructor_name": constructor_name,
    }


def is_openf1_quali_session_complete(
    openf1: OpenF1Client,
    quali_session: Mapping[str, Any],
    *,
    now_utc: Optional[datetime] = None,
    use_cache: bool = True,
    require_results: bool = False,
) -> bool:
    """True when an OpenF1 Qualifying session has ended or already published ``session_result``."""
    now = now_utc or datetime.now(timezone.utc)
    q_sk = _int_or_none(quali_session.get("session_key"))
    end_dt = _safe_iso_utc(quali_session.get("date_end"))
    start_dt = _safe_iso_utc(quali_session.get("date_start"))
    ended = end_dt is not None and end_dt <= now
    started = start_dt is None or start_dt <= now
    if not ended and not started:
        return False

    has_results = False
    if q_sk is not None:
        try:
            rows = _call_maybe_uncached(openf1.get_session_result, q_sk, use_cache=use_cache)
            if not rows and ended and use_cache:
                # Bypass any pre-finish empty cache once Qualifying's scheduled end time has passed.
                rows = _call_maybe_uncached(openf1.get_session_result, q_sk, use_cache=False)
            has_results = bool(rows)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("OpenF1 session_result check failed for %s: %s", q_sk, exc)
            has_results = False

    if require_results:
        return has_results
    return ended or has_results


def _openf1_quali_by_round(
    openf1: OpenF1Client,
    season: int,
    *,
    schedule: Optional[Sequence[Mapping[str, Any]]] = None,
    use_cache: bool = True,
) -> Tuple[Dict[int, Mapping[str, Any]], Dict[int, Mapping[str, Any]], Dict[int, Mapping[str, Any]]]:
    """Map 1-based season rounds to ``(meeting_by_round, quali_by_round, race_by_round)``."""
    races = _call_maybe_uncached(openf1.list_races, int(season), use_cache=use_cache)
    valid_mks = {_int_or_none(m.get("meeting_key")) for m in races} - {None}

    all_quali = _call_maybe_uncached(
        openf1.get_sessions, year=int(season), session_name="Qualifying", use_cache=use_cache
    )
    quali_sessions = [
        s
        for s in all_quali
        if str(s.get("session_name") or "").strip().lower() == "qualifying"
        and (not valid_mks or _int_or_none(s.get("meeting_key")) in valid_mks)
    ]

    all_race = _call_maybe_uncached(
        openf1.get_sessions, year=int(season), session_name="Race", use_cache=use_cache
    )
    race_sessions = [
        s
        for s in all_race
        if str(s.get("session_name") or "").strip().lower() == "race"
        and (not valid_mks or _int_or_none(s.get("meeting_key")) in valid_mks)
    ]

    meeting_by_mk = {int(m["meeting_key"]): m for m in races if _int_or_none(m.get("meeting_key")) is not None}
    quali_by_mk = {
        int(s["meeting_key"]): s for s in quali_sessions if _int_or_none(s.get("meeting_key")) is not None
    }
    race_by_mk = {
        int(s["meeting_key"]): s for s in race_sessions if _int_or_none(s.get("meeting_key")) is not None
    }

    meeting_by_round: Dict[int, Mapping[str, Any]] = {}
    quali_by_round: Dict[int, Mapping[str, Any]] = {}
    race_by_round: Dict[int, Mapping[str, Any]] = {}

    if schedule:
        for entry in schedule:
            rnd = _int_or_none(entry.get("round"))
            if rnd is None:
                continue
            mk = _int_or_none(entry.get("meeting_key"))
            rdate = entry.get("date") or entry.get("date_start")
            if mk is None:
                matched_r = match_session_to_race_date(race_sessions, rdate)
                mk = _int_or_none(matched_r.get("meeting_key")) if matched_r else None
            if mk is None:
                matched_q = match_session_to_race_date(quali_sessions, rdate, tolerance_days=2)
                mk = _int_or_none(matched_q.get("meeting_key")) if matched_q else None
            if mk is None and 1 <= rnd <= len(races):
                mk = _int_or_none(races[rnd - 1].get("meeting_key"))
            if mk is not None:
                if mk in meeting_by_mk:
                    meeting_by_round[rnd] = meeting_by_mk[mk]
                if mk in quali_by_mk:
                    quali_by_round[rnd] = quali_by_mk[mk]
                if mk in race_by_mk:
                    race_by_round[rnd] = race_by_mk[mk]

    for idx, meeting in enumerate(races, start=1):
        mk = _int_or_none(meeting.get("meeting_key"))
        if mk is None:
            continue
        meeting_by_round.setdefault(idx, meeting)
        if mk in quali_by_mk:
            quali_by_round.setdefault(idx, quali_by_mk[mk])
        if mk in race_by_mk:
            race_by_round.setdefault(idx, race_by_mk[mk])

    if not races and quali_sessions:
        for idx, qs in enumerate(quali_sessions, start=1):
            quali_by_round.setdefault(idx, qs)
            mk = _int_or_none(qs.get("meeting_key"))
            if mk is not None and mk in race_by_mk:
                race_by_round.setdefault(idx, race_by_mk[mk])

    return meeting_by_round, quali_by_round, race_by_round


def find_openf1_qualified_rounds(
    openf1: OpenF1Client,
    season: int,
    *,
    exclude_rounds: Optional[Set[int]] = None,
    schedule: Optional[Sequence[Mapping[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
    use_cache: bool = True,
    require_results: bool = False,
) -> Set[int]:
    """Return round numbers in ``season`` (not in ``exclude_rounds``) whose Qualifying is done on OpenF1."""
    if int(season) < config.IN_RACE_START_SEASON:
        return set()
    skip = set(exclude_rounds or ())
    try:
        _, quali_by_round, _ = _openf1_quali_by_round(
            openf1, int(season), schedule=schedule, use_cache=use_cache
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("OpenF1 qualifying session lookup unavailable for %s: %s", season, exc)
        return set()

    qualified: Set[int] = set()
    for rnd, q_sess in sorted(quali_by_round.items()):
        if rnd in skip:
            continue
        if is_openf1_quali_session_complete(
            openf1,
            q_sess,
            now_utc=now_utc,
            use_cache=use_cache,
            require_results=require_results,
        ):
            qualified.add(int(rnd))
    return qualified


def fetch_openf1_qualifying_race_data(
    openf1: OpenF1Client,
    season: int,
    round_number: int,
    *,
    race_meta: Optional[Mapping[str, Any]] = None,
    history: Optional[pd.DataFrame] = None,
    now_utc: Optional[datetime] = None,
    use_cache: bool = True,
) -> Optional[OpenF1QualifyingRace]:
    """Build ``RAW_PRE_RACE_COLUMNS`` rows from OpenF1 Qualifying when Jolpica is empty."""
    if int(season) < config.IN_RACE_START_SEASON:
        return None
    try:
        sched = [race_meta] if race_meta is not None else None
        meeting_by_round, quali_by_round, race_by_round = _openf1_quali_by_round(
            openf1, int(season), schedule=sched, use_cache=use_cache
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("OpenF1 qualifying fallback lookup failed for %s R%s: %s", season, round_number, exc)
        return None

    rnd = int(round_number)
    meeting = meeting_by_round.get(rnd) or {}
    q_sess = quali_by_round.get(rnd)
    r_sess = race_by_round.get(rnd)
    if q_sess is None and r_sess is None:
        return None

    meeting_key = (
        _int_or_none((q_sess or {}).get("meeting_key"))
        or _int_or_none((r_sess or {}).get("meeting_key"))
        or _int_or_none(meeting.get("meeting_key"))
    )
    q_sk = _int_or_none(q_sess.get("session_key")) if q_sess else None
    r_sk = _int_or_none(r_sess.get("session_key")) if r_sess else None

    now = now_utc or datetime.now(timezone.utc)
    quali_results: List[Dict[str, Any]] = []
    if q_sk is not None and q_sess is not None:
        end_dt = _safe_iso_utc(q_sess.get("date_end"))
        start_dt = _safe_iso_utc(q_sess.get("date_start"))
        ended = end_dt is not None and end_dt <= now
        started = start_dt is None or start_dt <= now
        if ended or started:
            try:
                quali_results = list(
                    _call_maybe_uncached(openf1.get_session_result, q_sk, use_cache=use_cache)
                )
                if not quali_results and ended and use_cache:
                    quali_results = list(
                        _call_maybe_uncached(openf1.get_session_result, q_sk, use_cache=False)
                    )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("OpenF1 qualifying session_result unavailable for %s: %s", q_sk, exc)

    starting_grid_rows: List[Dict[str, Any]] = []
    if r_sk is not None:
        try:
            starting_grid_rows = list(
                _call_maybe_uncached(openf1.get_starting_grid, r_sk, use_cache=use_cache)
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("OpenF1 starting_grid unavailable for %s: %s", r_sk, exc)

    if not quali_results and not starting_grid_rows:
        return None

    drivers_raw: List[Dict[str, Any]] = []
    for candidate_sk in (q_sk, r_sk):
        if candidate_sk is None:
            continue
        try:
            drivers_raw = list(
                _call_maybe_uncached(openf1.get_drivers, candidate_sk, use_cache=use_cache)
            )
            if drivers_raw:
                break
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("OpenF1 drivers unavailable for %s: %s", candidate_sk, exc)

    drivers_by_num: Dict[int, Mapping[str, Any]] = {}
    team_colours: Dict[int, str] = {}
    for d in drivers_raw:
        dn = _int_or_none(d.get("driver_number"))
        if dn is not None:
            drivers_by_num[dn] = d
            hex_col = _clean_hex_colour(d.get("team_colour"))
            if hex_col:
                team_colours[dn] = hex_col

    official_grid: Dict[int, int] = {}
    for g_row in starting_grid_rows:
        dn = _int_or_none(g_row.get("driver_number"))
        pos = _int_or_none(g_row.get("position"))
        if dn is not None and pos is not None:
            official_grid[dn] = pos

    fp_stats = (
        fetch_meeting_fp_stats(openf1, int(meeting_key), use_cache=use_cache)
        if meeting_key is not None
        else {}
    )

    rotation_deg: Optional[float] = None
    if meeting_key is not None:
        try:
            rotation_deg = openf1.get_circuit_rotation(int(meeting_key))
        except Exception:  # noqa: BLE001
            rotation_deg = None

    # Resolve race metadata (prefer Jolpica calendar metadata for exact circuit_id continuity)
    circuit_block = (race_meta or {}).get("Circuit") or {}
    gp_name = str(
        (race_meta or {}).get("raceName")
        or meeting.get("meeting_name")
        or (r_sess or q_sess or {}).get("location")
        or f"Round {rnd}"
    )
    circuit_name = str(
        circuit_block.get("circuitName")
        or (r_sess or q_sess or {}).get("circuit_short_name")
        or meeting.get("circuit_short_name")
        or (r_sess or q_sess or {}).get("location")
        or "Circuit"
    )
    circuit_id: Optional[str] = circuit_block.get("circuitId")
    if not circuit_id:
        try:
            from server.circuits import resolve_circuit_2d

            c2d = resolve_circuit_2d(
                circuit_key=(r_sess or q_sess or {}).get("circuit_key") or meeting.get("circuit_key"),
                name=circuit_name,
                grand_prix=gp_name,
            )
            if c2d and c2d.get("slug"):
                slug = str(c2d["slug"])
                circuit_id = _CIRCUIT_SLUG_TO_JOLPICA_ID.get(slug, slug)
        except Exception:  # noqa: BLE001
            circuit_id = None

    raw_date = (
        (race_meta or {}).get("date")
        or ((r_sess or {}).get("date_start") or "")[:10]
        or ((q_sess or {}).get("date_start") or "")[:10]
        or None
    )

    # Parse & sort qualifying rows (handling position=None DNQ/DNS cleanly at the back)
    parsed_entries: List[Dict[str, Any]] = []
    seen_numbers: Set[int] = set()
    for sr in quali_results:
        dn = _int_or_none(sr.get("driver_number"))
        if dn is None or dn in seen_numbers:
            continue
        seen_numbers.add(dn)
        pos = _int_or_none(sr.get("position"))
        q1, q2, q3, best_s = _parse_quali_durations(sr.get("duration"))
        parsed_entries.append(
            {
                "driver_number": dn,
                "raw_pos": pos if (pos is not None and pos > 0) else None,
                "q1_s": q1,
                "q2_s": q2,
                "q3_s": q3,
                "quali_best_s": best_s,
            }
        )

    # Include any starter present in starting_grid that was omitted from session_result
    for dn, g_pos in sorted(official_grid.items(), key=lambda kv: (kv[1], kv[0])):
        if dn not in seen_numbers:
            seen_numbers.add(dn)
            parsed_entries.append(
                {
                    "driver_number": dn,
                    "raw_pos": g_pos if not quali_results and g_pos > 0 else None,
                    "q1_s": None,
                    "q2_s": None,
                    "q3_s": None,
                    "quali_best_s": None,
                }
            )

    if not parsed_entries:
        return None

    parsed_entries.sort(
        key=lambda e: (
            0 if e["raw_pos"] is not None else 1,
            e["raw_pos"] if e["raw_pos"] is not None else 999,
            e["quali_best_s"] if e["quali_best_s"] is not None else float("inf"),
            e["driver_number"],
        )
    )

    use_official_grid = len(official_grid) >= max(2, len(parsed_entries) // 2)
    rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(parsed_entries, start=1):
        dn = int(entry["driver_number"])
        quali_pos = int(entry["raw_pos"]) if entry["raw_pos"] is not None else idx
        grid_pos = int(official_grid[dn]) if (use_official_grid and dn in official_grid) else quali_pos
        identity = resolve_openf1_driver_and_team(
            dn, drivers_by_num.get(dn, {}), int(season), history=history
        )
        fp = fp_stats.get(dn, {})
        rows.append(
            {
                "season": int(season),
                "round": rnd,
                "race_name": gp_name,
                "circuit_id": circuit_id,
                "circuit_name": circuit_name,
                "race_date": raw_date,
                "driver_id": identity["driver_id"],
                "driver_code": identity["driver_code"],
                "driver_number": dn,
                "driver_name": identity["driver_name"],
                "constructor_id": identity["constructor_id"],
                "constructor_name": identity["constructor_name"],
                "grid": grid_pos,
                "quali_position": quali_pos,
                "q1_s": entry["q1_s"],
                "q2_s": entry["q2_s"],
                "q3_s": entry["q3_s"],
                "quali_best_s": entry["quali_best_s"],
                "fp_best_pos": fp.get("fp_best_pos"),
                "fp_avg_pos": fp.get("fp_avg_pos"),
                "fp_gap_to_best_pct": fp.get("fp_gap_to_best_pct"),
                "fp_total_laps": fp.get("fp_total_laps"),
                "finish_position": None,
                "position_text": None,
                "status": None,
                "points": None,
                "laps_completed": None,
                "won": None,
                "podium": None,
                "is_podium": None,
                "dnf": None,
                "completed": False,
            }
        )

    return OpenF1QualifyingRace(
        rows=rows,
        meeting_key=meeting_key,
        session_key=r_sk if r_sk is not None else q_sk,
        quali_session_key=q_sk,
        rotation_deg=rotation_deg,
        team_colours=team_colours,
        grid_source="openf1_qualifying",
    )


def fetch_meeting_fp_stats(
    openf1: OpenF1Client,
    meeting_key: int,
    *,
    fp_session_keys: Optional[Set[int]] = None,
    use_cache: bool = True,
) -> Dict[int, Dict[str, float]]:
    """Aggregate Free Practice (FP1/FP2/FP3) classification & pace stats per driver.

    Uses a single ``session_result?meeting_key=...`` call filtered strictly to
    ``session_type == "Practice"`` sessions (zero leakage from Qualifying/Race).
    Returns ``{}`` cleanly when OpenF1 is unavailable or locked.
    """
    try:
        if fp_session_keys is None:
            fp_sessions = _call_maybe_uncached(
                openf1.get_sessions,
                meeting_key=int(meeting_key),
                session_type="Practice",
                use_cache=use_cache,
            )
            fp_session_keys = {
                int(s["session_key"])
                for s in fp_sessions
                if _int_or_none(s.get("session_key")) is not None
                and (
                    str(s.get("session_type") or "").strip().lower() in {"", "practice"}
                    and "qualifying" not in str(s.get("session_name") or "").lower()
                    and str(s.get("session_name") or "").strip().lower() != "race"
                )
            }
        if not fp_session_keys:
            return {}
        results = _call_maybe_uncached(
            openf1.get, "session_result", {"meeting_key": int(meeting_key)}, use_cache=use_cache
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.debug("OpenF1 FP stats unavailable for meeting %s: %s", meeting_key, exc)
        return {}

    # Compute session-best lap duration per Practice session for relative % gap
    by_session: Dict[int, List[Mapping[str, Any]]] = {}
    for row in results:
        sk = _int_or_none(row.get("session_key"))
        if sk in fp_session_keys:
            by_session.setdefault(sk, []).append(row)

    per_driver: Dict[int, Dict[str, List[float]]] = {}
    for sk, rows in by_session.items():
        durations = [
            float(r["duration"])
            for r in rows
            if isinstance(r.get("duration"), (int, float)) and float(r["duration"]) > 20.0
        ]
        best_dur = min(durations) if durations else None
        for r in rows:
            dn = _int_or_none(r.get("driver_number"))
            if dn is None:
                continue
            bucket = per_driver.setdefault(dn, {"pos": [], "gap_pct": [], "laps": []})
            pos = _int_or_none(r.get("position"))
            if pos is not None and pos > 0:
                bucket["pos"].append(float(pos))
            laps = _int_or_none(r.get("number_of_laps"))
            if laps is not None and laps >= 0:
                bucket["laps"].append(float(laps))
            dur = r.get("duration")
            if best_dur and isinstance(dur, (int, float)) and float(dur) >= best_dur:
                bucket["gap_pct"].append((float(dur) / best_dur - 1.0) * 100.0)

    out: Dict[int, Dict[str, float]] = {}
    for dn, b in per_driver.items():
        if not b["pos"] and not b["gap_pct"] and not b["laps"]:
            continue
        out[dn] = {
            "fp_best_pos": min(b["pos"]) if b["pos"] else float("nan"),
            "fp_avg_pos": float(np.mean(b["pos"])) if b["pos"] else float("nan"),
            "fp_gap_to_best_pct": min(b["gap_pct"]) if b["gap_pct"] else float("nan"),
            "fp_total_laps": float(sum(b["laps"])) if b["laps"] else float("nan"),
        }
    return out


def enrich_pre_race_with_fp(
    df: pd.DataFrame,
    openf1: OpenF1Client,
    *,
    start_season: int = config.IN_RACE_START_SEASON,
) -> pd.DataFrame:
    """Attach historical FP1/FP2/FP3 stats from OpenF1 to 2023+ rounds in ``df``."""
    out = df.copy()
    for col in ("fp_best_pos", "fp_avg_pos", "fp_gap_to_best_pct", "fp_total_laps"):
        if col not in out.columns:
            out[col] = np.nan

    seasons = sorted(int(s) for s in out["season"].dropna().unique() if int(s) >= int(start_season))
    for season in seasons:
        try:
            race_meetings = {int(m["meeting_key"]) for m in openf1.list_races(season)}
            race_sessions = [
                s
                for s in openf1.get_sessions(year=season, session_name="Race")
                if _int_or_none(s.get("meeting_key")) in race_meetings
            ]
            fp_sessions = openf1.get_sessions(year=season, session_type="Practice")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Skipping FP enrichment for %s: %s", season, exc)
            continue

        fp_by_meeting: Dict[int, Set[int]] = {}
        for s in fp_sessions:
            mk = _int_or_none(s.get("meeting_key"))
            sk = _int_or_none(s.get("session_key"))
            if mk is not None and sk is not None:
                fp_by_meeting.setdefault(mk, set()).add(sk)

        season_mask = out["season"] == season
        for rnd in sorted(int(r) for r in out.loc[season_mask, "round"].dropna().unique()):
            mask = season_mask & (out["round"] == rnd)
            # Skip if already populated
            if out.loc[mask, "fp_best_pos"].notna().any():
                continue
            rdate = out.loc[mask, "race_date"].iloc[0]
            matched = match_session_to_race_date(race_sessions, rdate)
            if not matched:
                continue
            mk = _int_or_none(matched.get("meeting_key"))
            if mk is None or mk not in fp_by_meeting:
                continue
            stats = fetch_meeting_fp_stats(openf1, mk, fp_session_keys=fp_by_meeting[mk])
            if not stats:
                continue
            nums = pd.to_numeric(out.loc[mask, "driver_number"], errors="coerce")
            for col in ("fp_best_pos", "fp_avg_pos", "fp_gap_to_best_pct", "fp_total_laps"):
                out.loc[mask, col] = nums.map(
                    lambda n, c=col: stats.get(int(n), {}).get(c, np.nan) if pd.notna(n) else np.nan
                )
        LOGGER.info("FP enrichment complete for season %s", season)
    return out


# --------------------------------------------------------------------------- #
# In-race snapshots (OpenF1)
# --------------------------------------------------------------------------- #
def _column(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _prepare_laps(
    laps: Sequence[Mapping[str, Any]], pits: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    df = pd.DataFrame(list(laps or []))
    if df.empty or not {"driver_number", "lap_number"} <= set(df.columns):
        return pd.DataFrame()
    df = df.dropna(subset=["driver_number", "lap_number"]).copy()
    df["driver_number"] = df["driver_number"].astype(int)
    df["lap_number"] = df["lap_number"].astype(int)
    df["lap_duration"] = pd.to_numeric(_column(df, "lap_duration"), errors="coerce")
    df["start_s"] = to_epoch_seconds(_column(df, "date_start"))
    df = df.sort_values(["driver_number", "lap_number"]).drop_duplicates(
        ["driver_number", "lap_number"], keep="last"
    ).reset_index(drop=True)

    next_start = df.groupby("driver_number")["start_s"].shift(-1)
    df["lap_end_s"] = (df["start_s"] + df["lap_duration"]).fillna(next_start)

    pit_laps: Set[Tuple[int, int]] = set()
    for pit in pits or []:
        driver = _int_or_none(pit.get("driver_number"))
        lap = _int_or_none(pit.get("lap_number"))
        if driver is not None and lap is not None:
            pit_laps.add((driver, lap))
    if "is_pit_out_lap" in df.columns:
        out_lap = df["is_pit_out_lap"].map(lambda v: bool(v) if v is not None and v == v else False)
    else:
        out_lap = pd.Series(False, index=df.index)
    in_or_out = [
        ((d, l) in pit_laps) or ((d, l - 1) in pit_laps)
        for d, l in zip(df["driver_number"], df["lap_number"])
    ]
    excluded = out_lap | pd.Series(in_or_out, index=df.index) | (df["lap_number"] <= 1)

    racing = df.loc[~excluded & df["lap_duration"].notna(), "lap_duration"]
    median = float(racing.median()) if len(racing) else float("nan")
    clean = df["lap_duration"].where(~excluded)
    if not np.isnan(median):
        clean = clean.where(clean <= 1.25 * median)  # drop SC / red-flag crawl laps
    df["clean_lap_s"] = clean
    df["pace_3_s"] = df.groupby("driver_number")["clean_lap_s"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    return df


def _result_lookup(session_result: Sequence[Mapping[str, Any]]) -> Dict[int, Dict[str, Any]]:
    lookup: Dict[int, Dict[str, Any]] = {}
    for row in session_result or []:
        number = _int_or_none(row.get("driver_number"))
        if number is None:
            continue
        lookup[number] = {
            "position": _int_or_none(row.get("position")),
            "laps": _int_or_none(row.get("number_of_laps")),
            "retired": bool(row.get("dnf") or row.get("dns") or row.get("dsq")),
        }
    return lookup


def _stint_table(stints: Sequence[Mapping[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    table: Dict[int, List[Dict[str, Any]]] = {}
    for stint in stints or []:
        number = _int_or_none(stint.get("driver_number"))
        if number is None:
            continue
        table.setdefault(number, []).append(
            {
                "stint_number": _int_or_none(stint.get("stint_number")),
                "lap_start": _int_or_none(stint.get("lap_start")),
                "compound": str(stint.get("compound") or "UNKNOWN").upper(),
                "age0": _int_or_none(stint.get("tyre_age_at_start")) or 0,
            }
        )
    for items in table.values():
        items.sort(key=lambda s: s["lap_start"] if s["lap_start"] is not None else 0)
    return table


def _stint_at(
    table: Mapping[int, Sequence[Mapping[str, Any]]], driver: int, completed: int
) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    chosen: Optional[Mapping[str, Any]] = None
    for stint in table.get(driver, []):
        start = stint["lap_start"] if stint["lap_start"] is not None else 1
        if start <= completed:
            chosen = stint
        else:
            break
    if chosen is None:
        return None, None, None
    start = chosen["lap_start"] if chosen["lap_start"] is not None else 1
    age = chosen["age0"] + (completed - start + 1)
    return chosen["compound"], age, chosen["stint_number"]


def build_race_snapshots(
    *,
    season: int,
    round_number: int,
    session_key: int,
    drivers: Sequence[Mapping[str, Any]],
    laps: Sequence[Mapping[str, Any]],
    positions: Sequence[Mapping[str, Any]],
    intervals: Sequence[Mapping[str, Any]],
    stints: Sequence[Mapping[str, Any]],
    pits: Sequence[Mapping[str, Any]],
    race_control: Sequence[Mapping[str, Any]],
    session_result: Sequence[Mapping[str, Any]],
    min_lap: int = config.FIRST_LIVE_SNAPSHOT_LAP,
) -> pd.DataFrame:
    """Turn raw OpenF1 endpoint rows into per-lap training snapshots.

    A snapshot is taken at the moment the race leader completes lap ``L``.  For
    every car still running, the state at that instant is read from the
    ``position`` / ``intervals`` streams, the car's own completed-lap count,
    its stint (compound/age), its pit stops so far and the track status.
    """
    empty = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    laps_df = _prepare_laps(laps, pits)
    if laps_df.empty:
        return empty

    results = _result_lookup(session_result)
    code_by_driver: Dict[int, str] = {}
    for driver in drivers or []:
        number = _int_or_none(driver.get("driver_number"))
        if number is not None:
            code_by_driver[number] = str(driver.get("name_acronym") or number)

    total_laps = int(laps_df["lap_number"].max())
    result_laps = [info["laps"] for info in results.values() if info["laps"]]
    if result_laps:
        total_laps = max(total_laps, max(result_laps))

    valid = laps_df.dropna(subset=["lap_end_s"]).sort_values(["driver_number", "lap_end_s"])
    if valid.empty:
        return empty

    winners = {number for number, info in results.items() if info["position"] == 1}
    podium_finishers = {
        number for number, info in results.items() if info["position"] is not None and info["position"] <= 3
    }
    if not winners:
        last = valid.sort_values(["lap_number", "lap_end_s"], ascending=[False, True])
        winners = {int(last.iloc[0]["driver_number"])}
    if not podium_finishers:
        last_by_driver = (
            valid.sort_values(["lap_number", "lap_end_s"], ascending=[False, True])
            .drop_duplicates("driver_number", keep="first")
        )
        podium_finishers = {int(n) for n in last_by_driver.iloc[:3]["driver_number"].tolist()}
    retired = {number for number, info in results.items() if info["retired"]}

    per_driver: Dict[int, Dict[str, np.ndarray]] = {}
    for number, group in valid.groupby("driver_number"):
        per_driver[int(number)] = {
            "ends": group["lap_end_s"].to_numpy(dtype=float),
            "laps": group["lap_number"].to_numpy(dtype=int),
            "durs": group["lap_duration"].to_numpy(dtype=float),
            "pace": group["pace_3_s"].to_numpy(dtype=float),
        }

    first_end = valid.groupby("lap_number")["lap_end_s"].min()
    clean = laps_df.dropna(subset=["clean_lap_s"]).sort_values("lap_number")
    overall_ref = float(clean["clean_lap_s"].median()) if len(clean) else float("nan")
    ref_by_lap: Dict[int, float] = {}
    for lap_no in first_end.index:
        subset = clean.loc[clean["lap_number"] <= lap_no, "clean_lap_s"]
        ref_by_lap[int(lap_no)] = float(subset.median()) if len(subset) else overall_ref

    stint_table = _stint_table(stints)
    pit_by_driver: Dict[int, np.ndarray] = {}
    for pit in pits or []:
        number = _int_or_none(pit.get("driver_number"))
        lap = _int_or_none(pit.get("lap_number"))
        if number is not None and lap is not None:
            pit_by_driver.setdefault(number, []).append(lap)  # type: ignore[arg-type]
    pit_arrays = {n: np.sort(np.asarray(v, dtype=int)) for n, v in pit_by_driver.items()}
    timeline = track_state_timeline(race_control)
    timeline_times = np.asarray([t for t, _ in timeline], dtype=float)
    timeline_states = np.asarray([s for _, s in timeline], dtype=int)

    records: List[Tuple[Any, ...]] = []
    for lap_no, t_s in first_end.items():
        lap_no = int(lap_no)
        if lap_no < min_lap or lap_no >= total_laps:
            continue
        if timeline_times.size:
            idx = int(np.searchsorted(timeline_times, t_s, side="right")) - 1
            state = int(timeline_states[idx]) if idx >= 0 else 0
        else:
            state = 0
        ref = ref_by_lap.get(lap_no, overall_ref)
        for number, info in per_driver.items():
            idx = int(np.searchsorted(info["ends"], t_s, side="right"))
            if idx == 0:
                continue
            if number in retired and t_s > info["ends"][-1]:
                continue
            completed = int(info["laps"][idx - 1])
            compound, age, stint_no = _stint_at(stint_table, number, completed)
            pit_count = (
                int(np.searchsorted(pit_arrays[number], completed, side="right"))
                if number in pit_arrays
                else 0
            )
            records.append(
                (
                    lap_no,
                    float(t_s),
                    number,
                    completed,
                    float(info["durs"][idx - 1]),
                    float(info["pace"][idx - 1]),
                    ref,
                    compound,
                    age,
                    stint_no,
                    pit_count,
                    state,
                )
            )
    if not records:
        return empty

    request = pd.DataFrame(
        records,
        columns=[
            "lap",
            "t_s",
            "driver_number",
            "laps_completed",
            "last_lap_s",
            "pace_3_s",
            "ref_lap_s",
            "compound",
            "tyre_age_laps",
            "stint_number",
            "pit_stops_done",
            "track_state",
        ],
    )
    request["driver_number"] = request["driver_number"].astype("int64")
    request = request.sort_values("t_s", kind="mergesort").reset_index(drop=True)

    pos_df = pd.DataFrame(list(positions or []))
    if not pos_df.empty and {"driver_number", "position", "date"} <= set(pos_df.columns):
        pos_df = pos_df.dropna(subset=["driver_number", "position"]).copy()
        pos_df["driver_number"] = pos_df["driver_number"].astype("int64")
        pos_df["t_s"] = to_epoch_seconds(pos_df["date"])
        pos_df["position"] = pd.to_numeric(pos_df["position"], errors="coerce")
        pos_df = pos_df.dropna(subset=["t_s", "position"])[["t_s", "driver_number", "position"]]
        pos_df = pos_df.sort_values("t_s", kind="mergesort")
        request = pd.merge_asof(request, pos_df, on="t_s", by="driver_number", direction="backward")
    else:
        request["position"] = np.nan

    int_df = pd.DataFrame(list(intervals or []))
    if not int_df.empty and {"driver_number", "date"} <= set(int_df.columns):
        int_df = int_df.dropna(subset=["driver_number"]).copy()
        int_df["driver_number"] = int_df["driver_number"].astype("int64")
        int_df["t_s"] = to_epoch_seconds(int_df["date"])
        int_df["gap_to_leader_s"] = pd.to_numeric(_column(int_df, "gap_to_leader"), errors="coerce")
        int_df["interval_s"] = pd.to_numeric(_column(int_df, "interval"), errors="coerce")
        int_df = int_df.dropna(subset=["t_s"])[["t_s", "driver_number", "gap_to_leader_s", "interval_s"]]
        int_df = int_df.sort_values("t_s", kind="mergesort")
        request = pd.merge_asof(request, int_df, on="t_s", by="driver_number", direction="backward")
    else:
        request["gap_to_leader_s"] = np.nan
        request["interval_s"] = np.nan

    request = request.dropna(subset=["position"]).copy()
    if request.empty:
        return empty
    request["position"] = request["position"].astype(int)
    # When the leader completes lap L, cars on the lead lap have finished L-1 or L
    # laps; only cars with fewer than L-1 completed laps are genuinely lapped.
    request["laps_down"] = (request["lap"] - request["laps_completed"] - 1).clip(lower=0).astype(int)
    leader = request["position"] == 1
    request.loc[leader, "gap_to_leader_s"] = 0.0
    request.loc[leader, "interval_s"] = 0.0

    request["season"] = int(season)
    request["round"] = int(round_number)
    request["session_key"] = int(session_key)
    request["total_laps"] = int(total_laps)
    request["driver_code"] = request["driver_number"].map(lambda n: code_by_driver.get(int(n), str(n)))
    request["final_position"] = request["driver_number"].map(
        lambda n: (results.get(int(n)) or {}).get("position")
    )
    request["won"] = request["driver_number"].isin(winners).astype(int)
    podium_col = np.where(
        request["final_position"].notna(),
        (pd.to_numeric(request["final_position"], errors="coerce") <= 3).astype(int),
        request["driver_number"].isin(podium_finishers).astype(int),
    )
    request["podium"] = podium_col
    request["is_podium"] = podium_col
    return (
        request[SNAPSHOT_COLUMNS]
        .sort_values(["lap", "position"], kind="mergesort")
        .reset_index(drop=True)
    )


def _fetch_race_snapshots(
    openf1: OpenF1Client, season: int, round_number: int, session_key: int
) -> pd.DataFrame:
    bundle = {
        name: openf1.get(name, {"session_key": session_key})
        for name in (
            "drivers",
            "laps",
            "position",
            "intervals",
            "stints",
            "pit",
            "race_control",
            "session_result",
        )
    }
    return build_race_snapshots(
        season=season,
        round_number=round_number,
        session_key=session_key,
        drivers=bundle["drivers"],
        laps=bundle["laps"],
        positions=bundle["position"],
        intervals=bundle["intervals"],
        stints=bundle["stints"],
        pits=bundle["pit"],
        race_control=bundle["race_control"],
        session_result=bundle["session_result"],
    )


def build_in_race_dataset(
    openf1: OpenF1Client,
    pre_race_raw: pd.DataFrame,
    start_season: int,
    end_season: int,
    existing: Optional[pd.DataFrame] = None,
    force: bool = False,
    save_each_season: bool = True,
) -> pd.DataFrame:
    """Lap-snapshot table for every completed race OpenF1 covers."""
    frames: List[pd.DataFrame] = []
    done: Set[Tuple[int, int]] = set()
    if existing is not None and not existing.empty and not force:
        frames.append(existing)
        done = {(int(s), int(r)) for s, r in zip(existing["season"], existing["round"])}

    completed = pre_race_raw[pre_race_raw["completed"].astype(bool)]
    races = completed.drop_duplicates(["season", "round"])[
        ["season", "round", "race_date", "race_name"]
    ]
    for season in range(int(start_season), int(end_season) + 1):
        season_races = races[races["season"] == season]
        if season_races.empty:
            continue
        try:
            meeting_keys = {int(m["meeting_key"]) for m in openf1.list_races(season)}
            sessions = [
                s
                for s in openf1.get_sessions(year=season, session_name="Race")
                if _int_or_none(s.get("meeting_key")) in meeting_keys
            ]
        except (OpenF1Error, KeyError) as exc:
            LOGGER.warning("OpenF1 season %s unavailable: %s", season, exc)
            continue

        used: Set[int] = set()
        season_new = 0
        for _, race in season_races.sort_values("round").iterrows():
            key = (int(race["season"]), int(race["round"]))
            session = match_session_to_race_date(sessions, race["race_date"], used)
            if session is None:
                LOGGER.warning("No OpenF1 race session for %s round %s (%s)", key[0], key[1], race["race_name"])
                continue
            session_key = int(session["session_key"])
            used.add(session_key)
            if key in done:
                continue
            try:
                snapshots = _fetch_race_snapshots(openf1, key[0], key[1], session_key)
            except OpenF1Error as exc:
                LOGGER.warning("Skipping %s round %s: %s", key[0], key[1], exc)
                continue
            if snapshots.empty:
                LOGGER.warning("No usable lap data for %s round %s (session %s)", key[0], key[1], session_key)
                continue
            frames.append(snapshots)
            season_new += 1
            LOGGER.info("%s R%02d %s: %s snapshots", key[0], key[1], race["race_name"], len(snapshots))
        if save_each_season and frames and season_new:
            save_dataset(pd.concat(frames, ignore_index=True), config.IN_RACE_RAW_PATH)

    if not frames:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Persistence + CLI
# --------------------------------------------------------------------------- #
def save_dataset(frame: pd.DataFrame, path: Any) -> None:
    """Atomically write a dataset as parquet."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(target)


def load_pre_race_raw(path: Any = None) -> pd.DataFrame:
    target = Path(path or config.PRE_RACE_RAW_PATH)
    if not target.exists():
        raise FileNotFoundError(
            f"{target} not found. Run `python -m ml.ingest_history` from backend/ first."
        )
    return pd.read_parquet(target)


def load_in_race_raw(path: Any = None) -> pd.DataFrame:
    target = Path(path or config.IN_RACE_RAW_PATH)
    if not target.exists():
        raise FileNotFoundError(
            f"{target} not found. Run `python -m ml.ingest_history` from backend/ first."
        )
    return pd.read_parquet(target)


def ingest(
    start_season: int,
    end_season: int,
    in_race_start: int,
    skip_in_race: bool = False,
    force: bool = False,
    jolpica: Optional[JolpicaClient] = None,
    openf1: Optional[OpenF1Client] = None,
) -> Dict[str, int]:
    """Run the full ingestion and return row counts."""
    config.ensure_directories()
    jolpica = jolpica or JolpicaClient()
    pre = build_pre_race_dataset(jolpica, start_season, end_season)
    save_dataset(pre, config.PRE_RACE_RAW_PATH)
    summary = {
        "pre_race_rows": int(len(pre)),
        "pre_race_races": int(pre.drop_duplicates(["season", "round"]).shape[0]) if len(pre) else 0,
        "in_race_rows": 0,
    }
    LOGGER.info("Pre-race dataset: %s rows over %s races", summary["pre_race_rows"], summary["pre_race_races"])
    if skip_in_race or pre.empty:
        return summary

    openf1 = openf1 or OpenF1Client()
    existing = None
    if config.IN_RACE_RAW_PATH.exists() and not force:
        existing = pd.read_parquet(config.IN_RACE_RAW_PATH)
    in_race = build_in_race_dataset(
        openf1,
        pre,
        max(start_season, in_race_start),
        end_season,
        existing=existing,
        force=force,
    )
    if not in_race.empty:
        save_dataset(in_race, config.IN_RACE_RAW_PATH)
    summary["in_race_rows"] = int(len(in_race))
    LOGGER.info("In-race dataset: %s snapshot rows", summary["in_race_rows"])
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the F1 Pit-Wall training datasets.")
    parser.add_argument("--start-season", type=int, default=config.TRAIN_START_SEASON)
    parser.add_argument("--end-season", type=int, default=config.current_season())
    parser.add_argument("--in-race-start", type=int, default=config.IN_RACE_START_SEASON)
    parser.add_argument("--skip-in-race", action="store_true", help="Only build the Jolpica pre-race dataset.")
    parser.add_argument("--force", action="store_true", help="Rebuild in-race snapshots for every race.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    config.configure_logging(args.verbose)
    summary = ingest(
        args.start_season,
        args.end_season,
        args.in_race_start,
        skip_in_race=args.skip_in_race,
        force=args.force,
    )
    LOGGER.info("Done: %s", summary)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
