#!/usr/bin/env python3
"""Serve the demo page with canned answers, for checking the interface itself.

The real server needs Postgres, a 1.5B router and a generation backend, which
is thirty seconds of model loading per restart and a GPU. That is the wrong
loop for working on a page, and it also means the ugly answer shapes are hard
to reach on purpose: a clarification, a narration that fails its grounding
check, a route with no chart, a specialist that errors.

So this serves the identical ``index.html`` against fixtures covering each of
those shapes. Pick one with a keyword:

    revenue / total        numeric, line chart, SQL and rows
    risk / say / language  textual, passages, no chart
    trend / line up        hybrid, chart and passages
    maybe / unclear        the clarification path
    ungrounded             a narration that fails the grounding check
    boom                   a 500, to check the error panel

    python scripts/demo_page_preview.py --port 8001

This is a page harness and nothing else. It never touches the database, loads
no weights, and must not be confused for the demo: the header reads PREVIEW so
nobody presents from it by accident.
"""

from __future__ import annotations

import argparse
import json
import re
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "src" / "chartgen" / "demo" / "static"

COMPANIES = {
    "ok": True,
    "companies": [
        {"ticker": t, "name": n, "first_year": 2023, "last_year": 2026,
         "first_fact_year": 2020, "last_fact_year": 2026, "filings": 3}
        for t, n in [
            ("AAPL", "Apple Inc."), ("ADBE", "Adobe Inc."),
            ("AMZN", "Amazon.com, Inc."), ("CRM", "Salesforce, Inc."),
            ("CSCO", "Cisco Systems, Inc."), ("GOOGL", "Alphabet Inc."),
            ("IBM", "International Business Machines"), ("INTC", "Intel Corporation"),
            ("META", "Meta Platforms, Inc."), ("MSFT", "Microsoft Corporation"),
            ("NFLX", "Netflix, Inc."), ("NVDA", "NVIDIA Corporation"),
            ("ORCL", "Oracle Corporation"), ("QCOM", "QUALCOMM Incorporated"),
            ("TSLA", "Tesla, Inc."), ("TXN", "Texas Instruments Incorporated"),
        ]
    ],
    "metrics": ["revenue", "operating_income", "net_income", "gross_profit",
                "rd_expense", "operating_cash_flow", "total_assets"],
}

HEALTH = {
    "ok": True,
    # The page reads this and draws a banner across the top. Without it the
    # preview is visually identical to the real demo, and canned Apple text
    # comes back for a question about two other companies.
    "preview": True,
    "router": "SavedFinetunedArm",
    "router_name": "saved[Qwen2.5-1.5B|lora-r64a128-lr0.0002-e3]  PREVIEW",
    "router_trained_on": "template/200-per-class/seed0",
    "router_metrics": {"free": 0.8219, "frame": 0.9589, "split": "test"},
    "backend": "preview-stub",
    "sql_specialist": True,
    "retrieval_specialist": True,
    "clarify_threshold": 0.60,
}

ROWS = [
    {"ticker": "AAPL", "fiscal_year": y, "metric": "revenue", "value": v}
    for y, v in [(2020, 274515000000), (2021, 365817000000), (2022, 394328000000),
                 (2023, 383285000000), (2024, 391035000000)]
]

LINE_SPEC = {
    "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
    "data": {"values": ROWS},
    "mark": {"type": "line", "point": True},
    "encoding": {
        "x": {"field": "fiscal_year", "type": "ordinal", "title": "fiscal year"},
        "y": {"field": "value", "type": "quantitative", "title": "revenue (USD)",
              "axis": {"format": "~s"}},
    },
    "height": 260,
}

PASSAGES = [
    {"chunk_id": 1841, "ticker": "AAPL", "company": "Apple Inc.",
     "section": "Item 1A Risk Factors", "fiscal_year": 2024, "similarity": 0.8231,
     "content": "The Company's business can be impacted by political events, "
                "trade and other international disputes, war, terrorism, natural "
                "disasters, public health issues, industrial accidents and other "
                "business interruptions. Substantially all of the Company's "
                "manufacturing is performed in whole or in part by outsourcing "
                "partners located primarily in Asia..."},
    {"chunk_id": 1902, "ticker": "AAPL", "company": "Apple Inc.",
     "section": "Item 7 MD&A", "fiscal_year": 2024, "similarity": 0.7715,
     "content": "The Company believes there is a reasonable possibility that it "
                "could experience supply shortages or interruptions, and that the "
                "effects could be material to its results of operations..."},
]


def trace(*stages):
    total = sum(s[1] for s in stages)
    return {
        "total_seconds": round(total, 4),
        "total_ms": round(total * 1000, 1),
        "stages": [
            {"name": n, "seconds": round(s, 4), "ms": round(s * 1000, 1),
             "ok": True, "detail": {}}
            for n, s in stages
        ],
    }


def numeric(question):
    return {
        "question": question, "route": "numeric", "confidence": 0.9412,
        "probabilities": {"numeric": 0.9412, "textual": 0.0231, "hybrid": 0.0357},
        "clarifying": False, "clarification": None,
        "sql": "SELECT ticker, fiscal_year, metric, value\n"
               "FROM v_annual_metrics\n"
               "WHERE ticker = 'AAPL' AND metric = 'revenue'\n"
               "  AND fiscal_year BETWEEN 2020 AND 2024\n"
               "ORDER BY fiscal_year;",
        "row_count": len(ROWS), "rows": ROWS, "passages": [],
        "chart": LINE_SPEC, "chart_mark": "line", "chart_warnings": [],
        "narration": {
            "text": "Apple's revenue rose from 274.5B in fiscal 2020 to 391.0B in "
                    "fiscal 2024, a gain of 42.4 percent over the period. The "
                    "climb was not steady: revenue peaked at 394.3B in 2022, fell "
                    "to 383.3B in 2023, then recovered to 391.0B in 2024.",
            "seconds": 1.8412, "grounded": True, "ungrounded_numbers": [],
            "used_passages": 0,
        },
        "trace": trace(("route", 0.0421), ("sql_generate", 1.2140),
                       ("sql_execute", 0.0312), ("chart", 0.0088),
                       ("narrate", 1.8412)),
        "errors": [],
    }


def textual(question):
    return {
        "question": question, "route": "textual", "confidence": 0.8874,
        "probabilities": {"numeric": 0.0402, "textual": 0.8874, "hybrid": 0.0724},
        "clarifying": False, "clarification": None, "sql": None,
        "row_count": 0, "rows": [], "passages": PASSAGES,
        "chart": None, "chart_mark": None, "chart_warnings": [],
        "narration": {
            "text": "Apple frames supply chain exposure around concentration "
                    "rather than cost. Substantially all manufacturing is "
                    "performed by outsourcing partners located primarily in Asia, "
                    "and the filing states a reasonable possibility of shortages "
                    "or interruptions whose effects could be material to results "
                    "of operations.",
            "seconds": 2.1044, "grounded": True, "ungrounded_numbers": [],
            "used_passages": 2,
        },
        "trace": trace(("route", 0.0398), ("embed_query", 0.0291),
                       ("retrieve", 0.1120), ("narrate", 2.1044)),
        "errors": [],
    }


def hybrid(question):
    d = numeric(question)
    d.update(
        route="hybrid", confidence=0.7216,
        probabilities={"numeric": 0.2012, "textual": 0.0772, "hybrid": 0.7216},
        passages=PASSAGES,
        chart_warnings=["two metrics share one axis; the scale is the larger one"],
    )
    d["narration"] = {
        "text": "Revenue grew 42.4 percent from 274.5B in 2020 to 391.0B in 2024, "
                "and the dip to 383.3B in 2023 lines up with what management "
                "describes as softening demand in Greater China alongside supply "
                "interruptions it calls reasonably possible.",
        "seconds": 2.6610, "grounded": True, "ungrounded_numbers": [],
        "used_passages": 2,
    }
    d["trace"] = trace(("route", 0.0444), ("sql_generate", 1.1902),
                       ("sql_execute", 0.0287), ("retrieve", 0.1331),
                       ("chart", 0.0091), ("narrate", 2.6610))
    return d


def clarifying(question):
    return {
        "question": question, "route": None, "confidence": 0.4118,
        "probabilities": {"numeric": 0.4118, "textual": 0.3002, "hybrid": 0.2880},
        "clarifying": True,
        "clarification": "Do you want the reported figures, what the filing says "
                         "about it, or both? The question could be answered from "
                         "either source and the router is below its confidence "
                         "threshold of 0.60.",
        "sql": None, "row_count": 0, "rows": [], "passages": [],
        "chart": None, "chart_mark": None, "chart_warnings": [],
        "narration": None,
        "trace": trace(("route", 0.0402), ("clarify", 0.6611)),
        "errors": [],
    }


def ungrounded(question):
    d = numeric(question)
    d["narration"] = {
        "text": "Apple's revenue rose from 274.5B in 2020 to 391.0B in 2024, and "
                "its operating margin expanded to 31.8 percent over the same "
                "period.",
        "seconds": 1.7701, "grounded": False,
        "ungrounded_numbers": ["31.8 percent"], "used_passages": 0,
    }
    return d


FIXTURES = [
    (r"\bboom\b|\berror\b", None, "error"),
    (r"ungrounded", ungrounded, "ungrounded"),
    (r"maybe|unclear|ambiguous", clarifying, "clarifying"),
    (r"trend|line up|lines up|alongside", hybrid, "hybrid"),
    (r"risk|say|says|language|describe|discuss", textual, "textual"),
]


def pick(question: str):
    """Which fixture, and its name. The name goes back in the response so the
    page can say which canned answer this is, rather than letting fixed Apple
    text pass for a reply to whatever was typed."""
    low = question.lower()
    for pattern, fn, name in FIXTURES:
        if re.search(pattern, low):
            return fn, name
    return numeric, "numeric (fallback: no keyword matched)"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"  {fmt % args}")

    def _json(self, status, payload):
        raw = json.dumps(payload, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _file(self, path: Path, ctype: str):
        if not path.is_file():
            self._json(404, {"error": f"missing {path}"})
            return
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._file(STATIC / "index.html", "text/html; charset=utf-8")
        elif self.path == "/health":
            self._json(200, HEALTH)
        elif self.path == "/companies":
            self._json(200, COMPANIES)
        elif self.path.startswith("/static/"):
            name = self.path[len("/static/"):].split("?")[0]
            target = (STATIC / name).resolve()
            if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
                self._json(404, {"error": "not found"})
                return
            ctype = {".css": "text/css", ".js": "application/javascript",
                     ".json": "application/json", ".svg": "image/svg+xml"}.get(
                         target.suffix, "application/octet-stream")
            self._file(target, ctype)
        else:
            self._json(404, {"error": f"no route {self.path}"})

    def do_POST(self):
        if self.path != "/ask":
            self._json(404, {"error": "no route"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        question = str(body.get("question") or "").strip()
        if not question:
            self._json(400, {"error": "question is required"})
            return
        fn, name = pick(question)
        # A little latency, so the thinking indicator and the elapsed timer are
        # actually exercised rather than skipped over.
        time.sleep(float(self.server.latency))
        if fn is None:
            self._json(500, {"error": "SqlSpecialistError: relation \"v_annual\" "
                                      "does not exist", "question": question})
            return
        payload = fn(question)
        payload["fixture"] = name
        self._json(200, payload)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--latency", type=float, default=1.1,
                    help="seconds to wait before answering")
    args = ap.parse_args(argv)

    if not (STATIC / "index.html").is_file():
        print(f"no index.html at {STATIC}", file=sys.stderr)
        return 1

    socketserver.TCPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.latency = args.latency
    print(f"PREVIEW page on http://{args.host}:{args.port}")
    print("  canned answers only. No database, no weights, not the demo.")
    print("  try: revenue / risk / trend / maybe / ungrounded / boom")
    print("  ctrl-c to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
