"""Live black-box probe of a deployed F1 Pit-Wall (no knowledge of internals).

Usage:  python scripts/live_blackbox.py https://f1-pitwall-steel.vercel.app [--ws]
Exit code is the number of FAILED checks.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Callable, List, Tuple

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://f1-pitwall-steel.vercel.app").rstrip("/")
WS = "--ws" in sys.argv
ORIGIN = "https://f1-pitwall-steel.vercel.app"
RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, fn: Callable[[], Tuple[bool, str]]) -> None:
    t0 = time.perf_counter()
    try:
        ok, note = fn()
    except Exception as exc:  # noqa: BLE001
        ok, note = False, f"EXC {type(exc).__name__}: {str(exc)[:120]}"
    dt = time.perf_counter() - t0
    RESULTS.append((name, ok, f"{note} [{dt:.2f}s]"))
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} {note} [{dt:.2f}s]", flush=True)


def get(path: str, **kw: Any) -> requests.Response:
    return requests.get(BASE + path, timeout=kw.pop("timeout", 90), **kw)


def post(path: str, body: Any = None, **kw: Any) -> requests.Response:
    return requests.post(BASE + path, json=body, timeout=kw.pop("timeout", 120), **kw)


def status_is(resp: requests.Response, *codes: int) -> Tuple[bool, str]:
    return resp.status_code in codes, f"HTTP {resp.status_code} {resp.text[:90]!r}" if resp.status_code not in codes else f"HTTP {resp.status_code}"


# ---- static shell -----------------------------------------------------------
for page in ("/", "/index.html", "/live.html", "/predictions.html", "/app.js", "/styles.css", "/sw.js", "/pwa-manifest.json", "/circuits_data.js"):
    check(f"static {page}", lambda p=page: status_is(get(p), 200))
check("static 404 path is not 5xx", lambda: status_is(get("/definitely-missing.xyz"), 404, 200))

# ---- core API ---------------------------------------------------------------
def _health():
    r = get("/api/health"); j = r.json()
    return r.status_code == 200 and j.get("status") == "ok" and "ws_supported" in j and j["models"]["pre_race"] is not None, f"serverless={j.get('serverless')} ws={j.get('ws_supported')}"
check("GET /api/health shape + models loaded", _health)

def _json_list(path, key, minimum):
    def run():
        r = get(path); j = r.json() if r.status_code == 200 else {}
        n = len(j.get(key, [])) if isinstance(j.get(key), list) else -1
        return r.status_code == 200 and n >= minimum, f"HTTP {r.status_code} {key}={n}"
    return run
check("GET /api/standings drivers>=20", _json_list("/api/standings", "drivers", 20))
check("GET /api/standings constructors>=10", _json_list("/api/standings", "constructors", 10))
check("GET /api/circuits >=26", lambda: (lambda r: (r.status_code == 200 and r.json()["count"] >= 26, f"count={r.json().get('count')}"))(get("/api/circuits")))
check("GET /api/next-race schedule", lambda: (lambda r: (r.status_code == 200 and bool(r.json().get("sessions")), f"HTTP {r.status_code} gp={r.json().get('grand_prix')}"))(get("/api/next-race")))
for yr in (2023, 2024, 2025, 2026):
    def _sessions(y=yr):
        r = get(f"/api/sessions?year={y}"); j = r.json() if r.status_code == 200 else {}
        s = j.get("sessions", [])
        ok = r.status_code == 200 and len(s) >= 10 and all("round" in x and "grand_prix" in x and "qualifying_completed" in x for x in s)
        rounds = [x["round"] for x in s]
        ok = ok and rounds == list(range(1, len(rounds) + 1))
        return ok, f"HTTP {r.status_code} n={len(s)} src={j.get('source')}"
    check(f"GET /api/sessions?year={yr} contiguous rounds", _sessions)

# ---- predictions: every 2026 round that is qualified ------------------------
def _predict(season, rnd):
    def run():
        r = post("/api/predict/post-quali", {"season": season, "round": rnd})
        if r.status_code != 200:
            return False, f"HTTP {r.status_code} {r.text[:100]!r}"
        p = r.json()["predictions"]; items = p["items"]
        s = sum(i["podium_prob_pct"] for i in items)
        w = sum(i["win_prob_pct"] for i in items)
        bounded = all(0 <= i["podium_prob_pct"] <= 100 and 0 <= i["win_prob_pct"] <= 100 for i in items)
        ranked = [i["podium_prob_pct"] for i in items] == sorted((i["podium_prob_pct"] for i in items), reverse=True)
        ok = abs(s - 300) < 0.6 and abs(w - 100) < 0.6 and bounded and ranked and len(items) >= 18
        return ok, f"n={len(items)} podium_sum={s:.1f} win_sum={w:.1f} model={p['model_name']}"
    return run
for rnd in (1, 5, 10, 15, 21, 22):
    check(f"POST predict 2026 R{rnd} invariants (300/100/sorted)", _predict(2026, rnd))
check("POST predict 2025 R10 invariants", _predict(2025, 10))
check("POST predict no body (latest qualified)", lambda: (lambda r: (r.status_code == 200, f"HTTP {r.status_code}"))(requests.post(BASE + "/api/predict/post-quali", timeout=120)))
check("POST predict empty JSON {}", lambda: status_is(post("/api/predict/post-quali", {}), 200))
check("POST predict round=99 -> 422", lambda: status_is(post("/api/predict/post-quali", {"season": 2026, "round": 99}), 422))
check("POST predict season=1900 -> 422", lambda: status_is(post("/api/predict/post-quali", {"season": 1900, "round": 1}), 422))
check("POST predict round='abc' -> 422", lambda: status_is(post("/api/predict/post-quali", {"season": 2026, "round": "abc"}), 422))
check("POST predict malformed JSON -> 422", lambda: status_is(requests.post(BASE + "/api/predict/post-quali", data="{bad", headers={"Content-Type": "application/json"}, timeout=60), 422))
check("POST predict unplayed R23 -> clean 4xx/200 (no 5xx)", lambda: (lambda r: (r.status_code < 500, f"HTTP {r.status_code} {r.text[:80]!r}"))(post("/api/predict/post-quali", {"season": 2026, "round": 23})))

# ---- race results -----------------------------------------------------------
for rnd in (1, 10, 21):
    def _rr(n=rnd):
        r = get(f"/api/race-results?season=2026&round={n}")
        if r.status_code != 200:
            return False, f"HTTP {r.status_code} {r.text[:100]!r}"
        j = r.json(); d = j.get("drivers", [])
        return len(d) >= 18 and d[0].get("position") == 1, f"drivers={len(d)} gp={j.get('grand_prix')}"
    check(f"GET /api/race-results 2026 R{rnd}", _rr)
check("GET /api/race-results round=0 -> 422", lambda: status_is(get("/api/race-results?season=2026&round=0"), 422))
check("GET /api/race-results future R23 -> no 5xx", lambda: (lambda r: (r.status_code < 500, f"HTTP {r.status_code}"))(get("/api/race-results?season=2026&round=23")))

# ---- security / abuse -------------------------------------------------------
for bad in ("http://127.0.0.1/x.mp3", "http://169.254.169.254/latest/meta-data/", "https://evil.example.com/a.mp3", "file:///etc/passwd", "http://localhost:8000/api/health", "short"):
    check(f"SSRF guard transcribe {bad[:40]}", lambda b=bad: (lambda r: (r.status_code in (400, 422), f"HTTP {r.status_code}"))(get("/api/radio/transcribe", params={"url": b})))
check("SQLi-ish circuit id -> 403/404", lambda: status_is(get("/api/circuits/'%20OR%201=1--"), 403, 404))
check("Path traversal circuit id -> 404", lambda: status_is(get("/api/circuits/..%2f..%2fetc%2fpasswd"), 404))
check("Path traversal static -> not 200 file leak", lambda: (lambda r: (r.status_code != 200 or "root:" not in r.text, f"HTTP {r.status_code}"))(get("/..%2f..%2f.env")))
check("sessions year=1999 -> 422", lambda: status_is(get("/api/sessions?year=1999"), 422))
check("sessions year=abc -> 422", lambda: status_is(get("/api/sessions?year=abc"), 422))
check("mode invalid -> 422", lambda: status_is(post("/api/mode", {"mode": "hack"}), 422))
check("replay control without load -> 400", lambda: status_is(post("/api/replay/control", {"action": "pause"}), 400))
check("wrong method on predict -> 404/405", lambda: status_is(get("/api/predict/post-quali"), 404, 405))
check("oversized body does not 5xx", lambda: (lambda r: (r.status_code < 500, f"HTTP {r.status_code}"))(post("/api/predict/post-quali", {"season": 2026, "round": 1, "pad": "x" * 2_000_000})))

# ---- CORS -------------------------------------------------------------------
for origin, expect in ((ORIGIN, True), ("https://evil.example.com", False), ("chrome-extension://abc", True), ("https://x.vercel.app.evil.com", False)):
    def _cors(o=origin, e=expect):
        r = requests.options(BASE + "/api/health", headers={"Origin": o, "Access-Control-Request-Method": "GET"}, timeout=60)
        got = r.headers.get("access-control-allow-origin")
        return (got == o) == e, f"allow-origin={got!r}"
    check(f"CORS preflight {origin} allowed={expect}", _cors)

# ---- concurrency / consistency ---------------------------------------------
def _concurrent():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        rs = list(ex.map(lambda _: post("/api/predict/post-quali", {"season": 2026, "round": 22}), range(8)))
    sigs = {json.dumps([i["driver_code"] for i in r.json()["predictions"]["items"][:3]]) for r in rs if r.status_code == 200}
    return all(r.status_code == 200 for r in rs) and len(sigs) == 1, f"codes={[r.status_code for r in rs]} unique_top3={len(sigs)}"
check("8 concurrent predictions: all 200 + identical top3", _concurrent)

def _stability():
    ok = 0
    for _ in range(12):
        r = get("/api/sessions?year=2026"); ok += r.status_code == 200
    return ok == 12, f"{ok}/12 OK"
check("12x sequential /api/sessions stays 200", _stability)

# ---- websocket --------------------------------------------------------------
if WS:
    def _ws():
        import asyncio
        import websockets
        url = BASE.replace("https:", "wss:").replace("http:", "ws:") + "/ws/live"
        async def run():
            async with websockets.connect(url, open_timeout=60, additional_headers={"Origin": ORIGIN}) as w:
                await w.send("ping")
                for _ in range(10):
                    m = json.loads(await asyncio.wait_for(w.recv(), 30))
                    if m.get("type") == "pong":
                        return True, "pong"
                return False, "no pong"
        return asyncio.run(run())
    check("WS /ws/live ping->pong", _ws)

fails = [r for r in RESULTS if not r[1]]
print(f"\nTOTAL {len(RESULTS)}  PASS {len(RESULTS) - len(fails)}  FAIL {len(fails)}")
for n, _, note in fails:
    print("  FAILED:", n, "->", note)
sys.exit(len(fails))
