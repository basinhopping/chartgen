"""The demo server.

Built on ``http.server`` rather than FastAPI, deliberately. The demo needs two
routes and runs on one laptop in front of one room; a stdlib server does that
with no dependency to install on the machine the presentation runs on, and no
version skew the morning of. If this ever needed concurrency or auth the choice
would be wrong, and it does not.

Routes:

    GET  /            the single page
    GET  /health      is the pipeline wired up, and which router is answering
    GET  /companies   what can be asked about: the ingested companies and years
    POST /ask         {"question": "..."} -> the full answer with its trace

The trace is the point of the interface. A plain chat box would make the system
look like any hosted assistant and hide everything the project built: the route
decision, its confidence, which specialists ran, and where the seconds went. So
the page is a chat box with all of that one disclosure away, rather than a chat
box that hides it.

``/companies`` exists because the corpus is sixteen companies and five years,
and a demo question about a seventeenth returns an empty chart that looks like
a bug in the system rather than a question outside the data. The page lists
what is there, so the bound is visible before anyone types.
"""

from __future__ import annotations

import json
import os
import socketserver
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from chartgen.config import Settings

STATIC_DIR = Path(__file__).resolve().parent / "static"

#: One JSON object per question, appended. JSONL rather than a table because a
#: demo log wants to survive a schema that is still moving, and because the
#: file can be read by anything without a database connection.
#:
#: It earns its keep twice. During development it removes the copy-and-paste
#: loop: the log is the transcript. Afterwards every line is a labelled
#: example, question plus the route the system chose plus whether it worked,
#: which is the training set for the next version of the router.
_LOG_LOCK = threading.Lock()

#: How many questions may be in the pipeline at once.
#:
#: MEASURED, not reasoned about. scripts/load_test.py walks the concurrency up
#: against the real server and on an RTX 5060 Ti with the 1.5B router ensemble
#: and the 1.5B narrator resident it reported:
#:
#:     at once   answers/sec   p50     p95
#:           1          0.15   6.5s    6.3s
#:           2          0.26   7.2s    7.5s     <- best
#:           4          0.14  22.3s   30.5s
#:
#: Throughput nearly doubles from one to two, then falls BELOW the single-user
#: rate at four. The cause is not memory: VRAM moved only 9.3 to 9.7 GB of 16.
#: It is one GPU's compute, where four interleaved generations each run at a
#: quarter speed and the switching costs the rest.
#:
#: So two is the ceiling worth shipping, and more people are served by queueing
#: behind it rather than piling onto it. Override for an experiment with
#: CHARTGEN_MAX_CONCURRENT, and re-run the load test on different hardware
#: rather than trusting this number.
MAX_CONCURRENT_ASKS = int(os.environ.get("CHARTGEN_MAX_CONCURRENT", "2"))
_ASK_LOCK = threading.Semaphore(MAX_CONCURRENT_ASKS)
_WAITING_LOCK = threading.Lock()
_WAITING = 0


def _enter_queue() -> int:
    global _WAITING
    with _WAITING_LOCK:
        _WAITING += 1
        return _WAITING


def _leave_queue() -> None:
    global _WAITING
    with _WAITING_LOCK:
        _WAITING = max(0, _WAITING - 1)


def queue_depth() -> int:
    with _WAITING_LOCK:
        return _WAITING


def append_log(path: Path | None, record: dict[str, Any]) -> None:
    """Append one record. Never raises: a demo must not die over its log."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str, ensure_ascii=False)
        with _LOG_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:  # pragma: no cover
        print(f"  [log] could not write: {exc}")


def summarise_answer(question: str, payload: dict[str, Any],
                     elapsed_ms: float, status: int) -> dict[str, Any]:
    """The fields worth keeping, flattened so the file greps well."""
    narration = payload.get("narration") or {}
    trace = payload.get("trace") or {}
    stages = {s.get("name"): s.get("ms") for s in trace.get("stages", [])}
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "question": question,
        "status": status,
        "route": payload.get("route"),
        "confidence": payload.get("confidence"),
        "probabilities": payload.get("probabilities"),
        "clarifying": payload.get("clarifying"),
        "clarification": payload.get("clarification"),
        "sql": payload.get("sql"),
        "row_count": payload.get("row_count"),
        "n_passages": len(payload.get("passages") or []),
        "chart_mark": payload.get("chart_mark"),
        "chart_warnings": payload.get("chart_warnings"),
        "narration": narration.get("text"),
        "grounded": narration.get("grounded"),
        "ungrounded_numbers": narration.get("ungrounded_numbers"),
        "errors": payload.get("errors"),
        "total_ms": trace.get("total_ms") or round(elapsed_ms, 1),
        "stage_ms": stages,
    }


class _Handler(BaseHTTPRequestHandler):
    pipeline: Any = None
    settings: Settings | None = None
    log_path: Path | None = None
    server_version = "chartgen/0.1"

    # Quieter log line; the default prints a full request line per asset.
    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"  [{self.address_string()}] {fmt % args}")

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send_json(200, self._health())
        elif self.path == "/companies":
            self._send_json(200, self._companies())
        elif self.path == "/queue":
            # Polled by the page while a question is in flight, so a wait
            # behind other people reads as a queue rather than a hang.
            self._send_json(200, {"waiting": queue_depth(),
                                  "concurrent": MAX_CONCURRENT_ASKS})
        elif self.path.startswith("/static/"):
            name = self.path[len("/static/") :].split("?")[0]
            # Resolve and confirm containment, so a crafted path cannot read
            # outside the static directory.
            target = (STATIC_DIR / name).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send_json(404, {"error": "not found"})
                return
            ctype = {
                ".css": "text/css", ".js": "application/javascript",
                ".json": "application/json", ".svg": "image/svg+xml",
            }.get(target.suffix, "application/octet-stream")
            self._send_file(target, ctype)
        else:
            self._send_json(404, {"error": f"no route {self.path}"})

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:
        if self.path != "/ask":
            self._send_json(404, {"error": f"no route {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"bad request body: {exc}"})
            return

        question = str(body.get("question") or "").strip()
        if not question:
            self._send_json(400, {"error": "question is required"})
            return
        if len(question) > 2000:
            self._send_json(400, {"error": "question too long"})
            return

        route = body.get("route") or None
        # The page sets this to False when the turn is a reply to a clarifying
        # question, so the router commits instead of asking again.
        allow_clarification = body.get("allow_clarification")
        if allow_clarification is not None:
            allow_clarification = bool(allow_clarification)
        started = time.perf_counter()
        _enter_queue()
        try:
            with _ASK_LOCK:
                answer = self.pipeline.answer(
                    question, force_route=route,
                    allow_clarification=allow_clarification)
            payload = answer.to_dict()
            elapsed = (time.perf_counter() - started) * 1000
            self._send_json(200, payload)
            append_log(self.log_path,
                       summarise_answer(question, payload, elapsed, 200))
        except Exception as exc:
            # A demo must not show a stack trace on a projector, but the detail
            # has to go somewhere, so it goes to the console and the log.
            traceback.print_exc()
            elapsed = (time.perf_counter() - started) * 1000
            self._send_json(500, {
                "error": f"{type(exc).__name__}: {exc}",
                "question": question,
            })
            append_log(self.log_path, {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "question": question, "status": 500,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "total_ms": round(elapsed, 1),
            })
        finally:
            _leave_queue()

    # -------------------------------------------------------------- helpers
    def _health(self) -> dict[str, Any]:
        pipeline = self.pipeline
        router = getattr(pipeline, "router", None)
        # The arm's own name, not just its class. "TfidfArm" and
        # "SavedFinetunedArm" are both routers; which one is answering is the
        # difference between the demo matching the reported numbers and not,
        # so it goes on the page rather than only in the launch log.
        health = {
            "ok": pipeline is not None,
            "router": type(router).__name__,
            "router_name": getattr(router, "name", None),
            "backend": getattr(getattr(pipeline, "backend", None), "name", None),
            "sql_specialist": pipeline.sql_specialist is not None if pipeline else False,
            "retrieval_specialist": (
                pipeline.retrieval_specialist is not None if pipeline else False
            ),
            "clarify_threshold": getattr(pipeline, "clarify_threshold", None),
        }
        manifest = getattr(router, "manifest", None)
        if manifest is not None:
            health["router_trained_on"] = getattr(manifest, "trained_on", None)
            health["router_metrics"] = getattr(manifest, "metrics", None)
        return health

    def _companies(self) -> dict[str, Any]:
        """What the corpus actually holds. Queried, never hardcoded.

        Read through the read-only role, the same way the SQL specialist runs,
        so a page that lists a company proves the demo can also query it.
        """
        try:
            from chartgen.db.engine import connect_readonly

            with connect_readonly(self.settings) as conn:
                with conn.cursor() as cur:
                    # Two different year ranges, and conflating them is what
                    # made the panel say Apple stops at 2025 while a 2026
                    # figure answers fine. Filings are the years with PROSE.
                    # Facts reach further back and forward, because each 10-K
                    # carries three years of income statement.
                    cur.execute(
                        "SELECT c.ticker, c.name, min(f.fiscal_year), "
                        "       max(f.fiscal_year), count(*) "
                        "FROM companies c JOIN filings f USING (cik) "
                        "GROUP BY c.ticker, c.name ORDER BY c.ticker"
                    )
                    companies = [
                        {"ticker": t, "name": n, "first_year": lo,
                         "last_year": hi, "filings": k}
                        for t, n, lo, hi, k in cur.fetchall()
                    ]
                    cur.execute(
                        "SELECT ticker, min(fiscal_year), max(fiscal_year) "
                        "FROM v_annual_metrics GROUP BY ticker"
                    )
                    facts = {t: (lo, hi) for t, lo, hi in cur.fetchall()}
                    for entry in companies:
                        lo_hi = facts.get(entry["ticker"])
                        if lo_hi:
                            entry["first_fact_year"] = lo_hi[0]
                            entry["last_fact_year"] = lo_hi[1]
                    cur.execute(
                        "SELECT DISTINCT metric FROM metric_map ORDER BY metric")
                    metrics = [row[0] for row in cur.fetchall()]
            return {"ok": True, "companies": companies, "metrics": metrics}
        except Exception as exc:
            # The page degrades to a plain input rather than failing to load.
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "companies": [], "metrics": []}

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json(404, {"error": f"missing {path.name}"})
            return
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def make_server(
    pipeline: Any,
    settings: Settings | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    log_path: Path | None = None,
) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (_Handler,), {
        "pipeline": pipeline,
        "settings": settings,
        "log_path": Path(log_path) if log_path else None,
    })
    # Avoid "Address already in use" when restarting during a rehearsal.
    socketserver.TCPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), handler)


def serve(
    settings: Settings | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    offline: bool = False,
    pipeline: Any = None,
    router_kind: str = "auto",
    router_path: str | None = None,
    embedder_kind: str | None = None,
    log_path: str | None = None,
) -> None:
    """Build the pipeline and serve it.

    ``router_kind`` and ``embedder_kind`` are forwarded rather than defaulted
    here, so ``chartgen serve --router saved`` means the same thing as
    ``chartgen ask --router saved``. They were not forwarded before, which made
    the two entry points capable of disagreeing about which arm answers while
    both looked correct.
    """
    from chartgen.cli import _build_pipeline

    settings = settings or Settings.load()
    pipeline = pipeline or _build_pipeline(
        settings, offline=offline, embedder_kind=embedder_kind,
        router_kind=router_kind, router_path=router_path,
    )
    httpd = make_server(pipeline, settings, host, port, log_path=log_path)
    print(f"chartgen demo on http://{host}:{port}")
    if log_path:
        print(f"  log:     {log_path}")
    print(f"  router:  {getattr(pipeline.router, 'name', type(pipeline.router).__name__)}")
    print(f"  backend: {getattr(pipeline.backend, 'name', '?')}")
    print(f"  clarify threshold: {pipeline.clarify_threshold}")
    print("  ctrl-c to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.shutdown()
        httpd.server_close()


def serve_in_thread(
    pipeline: Any, host: str = "127.0.0.1", port: int = 0
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    """Start the server on a background thread. Used by the tests."""
    httpd = make_server(pipeline, None, host, port)
    actual_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread, actual_port
