"""Generation backends.

One interface, three implementations:

``StubBackend``          deterministic, rule-based, no weights. Default in tests.
``TransformersBackend``  a local HF causal LM. The node and his 16 GB GPU.
``OllamaBackend``        an already-running Ollama server.

The stub is the reason the orchestrator, the chart layer and the demo server are
all testable without a GPU. It is not a mock that returns fixed strings: it
parses the request well enough to emit plausible SQL, a route label, a chart
spec or a narration, so the surrounding plumbing -- validation, execution,
rendering, tracing -- is genuinely exercised. A mock returning `"SELECT 1"` would
pass every test while proving nothing about whether the SQL validator and the
chart builder agree on the shape of a result set.

What the stub is *not* is a research result. Any number produced with
``CHARTGEN_LLM_BACKEND=stub`` is a plumbing check, and the run record carries the
backend name so a stub number can never be mistaken for a real one.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMBackend(Protocol):
    name: str

    def generate(self, system: str, user: str, max_new_tokens: int = 512) -> str: ...


@dataclass
class GenerationStats:
    calls: int = 0
    total_seconds: float = 0.0
    total_output_chars: int = 0
    per_call: list[float] = field(default_factory=list)

    def record(self, seconds: float, output: str) -> None:
        self.calls += 1
        self.total_seconds += seconds
        self.total_output_chars += len(output)
        self.per_call.append(seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "total_seconds": round(self.total_seconds, 4),
            "mean_seconds": round(self.total_seconds / self.calls, 4) if self.calls else 0.0,
            "total_output_chars": self.total_output_chars,
        }


# ---------------------------------------------------------------------------
# Stub
# ---------------------------------------------------------------------------

_TICKERS = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "alphabet": "GOOGL",
    "google": "GOOGL", "amazon": "AMZN", "meta": "META", "tesla": "TSLA",
    "intel": "INTC", "cisco": "CSCO", "adobe": "ADBE", "salesforce": "CRM",
    "oracle": "ORCL", "broadcom": "AVGO", "qualcomm": "QCOM", "netflix": "NFLX",
}

_METRIC_PHRASES = [
    ("research and development", "research_and_development"),
    ("stock-based compensation", "stock_based_compensation"),
    ("operating cash flow", "operating_cash_flow"),
    ("cash and equivalents", "cash_and_equivalents"),
    ("stockholders equity", "stockholders_equity"),
    ("total liabilities", "total_liabilities"),
    ("earnings per share", "earnings_per_share"),
    ("operating income", "operating_income"),
    ("cost of revenue", "cost_of_revenue"),
    ("capital expenditure", "capital_expenditure"),
    ("total assets", "total_assets"),
    ("gross profit", "gross_profit"),
    ("net income", "net_income"),
    ("long term debt", "long_term_debt"),
    ("advertising", "advertising"),
    ("restructuring", "restructuring"),
    ("impairment", "impairment"),
    ("inventory", "inventory"),
    ("revenue", "revenue"),
]


class StubBackend:
    """Rule-based stand-in. Deterministic for a given input."""

    name = "stub"

    def __init__(self) -> None:
        self.stats = GenerationStats()
        self.last_system = ""
        self.last_user = ""

    def generate(self, system: str, user: str, max_new_tokens: int = 512) -> str:
        started = time.perf_counter()
        self.last_system, self.last_user = system, user
        out = self._dispatch(system, user)
        self.stats.record(time.perf_counter() - started, out)
        return out

    def _dispatch(self, system: str, user: str) -> str:
        blob = f"{system}\n{user}".lower()
        # Order matters: several prompts mention charts and routes. Each branch
        # keys on a string unique to that prompt's system message rather than a
        # generic word like "chart", which appears in most of them.
        if "postgresql select" in blob or "v_annual_metrics" in system.lower():
            return self._sql(user)
        if "classify a question" in blob or "reply with one word" in blob:
            return self._route(user)
        if '"mark"' in system or "line|bar|point|area" in system:
            return self._chart(user)
        if "clarif" in blob or "ask the user" in blob:
            return self._clarify(user)
        # A textual answer has no chart and no figures. Keyed on a phrase unique
        # to SUMMARIZE_SYSTEM, before the chart narration branch, because
        # falling through to _narrate produces "The chart above shows the
        # requested figures" for an answer with no chart.
        if "there is no chart" in blob or "filing text alone" in blob:
            return self._summarize(user)
        return self._narrate(user)

    # -- summarize from passages -------------------------------------------
    @staticmethod
    def _summarize(user: str) -> str:
        """Quote the first excerpt rather than inventing prose about it.

        The stub exists to prove plumbing, so it reports what it was given. A
        stub that paraphrased would be the one part of the pipeline whose output
        is not traceable to its input.
        """
        excerpts: list[str] = []
        for raw in user.splitlines():
            stripped = raw.strip()
            if stripped.startswith("[") and "]" in stripped:
                body = stripped.split("]", 1)[1].strip()
                if ":" in body:
                    body = body.split(":", 1)[1].strip()
                if body:
                    excerpts.append(body)
        if not excerpts:
            return ("The filing text retrieved did not answer the question. "
                    "[stub narration: no model loaded]")
        first = excerpts[0]
        cut = first[:240].rsplit(" ", 1)[0] if len(first) > 240 else first
        # No count. The stub only ever sees the first few excerpts the prompt
        # carries, so "4 excerpt(s) were retrieved" was reporting the prompt cap
        # and contradicting the trace, which said 8. The real count is in the
        # trace; a second number that means something narrower is worse than
        # none.
        return f"The filing says: \"{cut}\". [stub narration: no model loaded]"

    # -- route --------------------------------------------------------------
    @staticmethod
    def _route(user: str) -> str:
        q = user.lower()
        numeric_cues = any(
            w in q for w in ("how much", "what was", "plot", "chart", "rank",
                             "highest", "lowest", "growth rate", "average",
                             "total", "figure", "trend", "how many")
        )
        textual_cues = any(
            w in q for w in ("say", "says", "describe", "risk factor", "cite",
                             "warn", "concern", "language", "characterize",
                             "mention", "in its own words", "qualitative",
                             "position on", "mitigat")
        )
        if numeric_cues and textual_cues:
            return "hybrid"
        if textual_cues:
            return "textual"
        if numeric_cues:
            return "numeric"
        return "numeric"

    # -- sql ----------------------------------------------------------------
    @staticmethod
    def _sql(user: str) -> str:
        q = user.lower()
        ticker = None
        for name, sym in _TICKERS.items():
            if name in q:
                ticker = sym
                break
        if ticker is None:
            match = re.search(r"\b([A-Z]{2,5})\b", user)
            if match and match.group(1) in set(_TICKERS.values()):
                ticker = match.group(1)

        metric = "revenue"
        for phrase, key in _METRIC_PHRASES:
            if phrase in q:
                metric = key
                break

        years = [int(y) for y in re.findall(r"\b(19|20)\d{2}\b", user)] or []
        years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", user)]

        where = [f"metric = '{metric}'"]
        if ticker:
            where.append(f"ticker = '{ticker}'")
        if len(years) == 1:
            where.append(f"fiscal_year = {years[0]}")
        elif len(years) >= 2:
            where.append(f"fiscal_year BETWEEN {min(years)} AND {max(years)}")

        cols = "fiscal_year, value, unit" if ticker else "ticker, fiscal_year, value, unit"
        order = "fiscal_year" if ticker else "value DESC"
        return (
            "```sql\n"
            f"SELECT {cols}\nFROM v_annual_metrics\n"
            f"WHERE {' AND '.join(where)}\n"
            f"ORDER BY {order}\nLIMIT 500\n"
            "```"
        )

    # -- chart --------------------------------------------------------------
    @staticmethod
    def _chart(user: str) -> str:
        wants_bar = any(w in user.lower() for w in ("bar", "rank", "compare", "by company"))
        return json.dumps({"mark": "bar" if wants_bar else "line",
                           "x": "auto", "y": "value",
                           "title": "Generated chart"})

    # -- narration ----------------------------------------------------------
    @staticmethod
    def _narrate(user: str) -> str:
        """Compose from the computed summary lines in the prompt.

        Reads the First/Last/Change/High/Low lines that
        ``narrate.render_data_block`` puts in the prompt rather than scraping
        arbitrary digits, so the stub's output is grounded for the same reason a
        real model's should be: the figures were computed, not invented.
        """
        def line(prefix: str) -> str | None:
            for raw in user.splitlines():
                if raw.strip().startswith(prefix):
                    return raw.split(":", 1)[1].strip()
            return None

        sentences: list[str] = []
        highest, lowest = line("Highest"), line("Lowest")
        if highest and lowest:
            # Categorical comparison: the data block says explicitly not to
            # describe a trend, so the stub does not either.
            sentences.append(f"{highest} is the highest and {lowest} the lowest.")
            spread = line("Spread high to low")
            if spread:
                sentences.append(f"The spread between them is {spread}.")
        else:
            first, last = line("First"), line("Last")
            change = line("Change")
            single = line("Single value")
            note = any(l.strip().startswith("NOTE:") for l in user.splitlines())
            if first and last:
                sentences.append(f"The series moves from {first} to {last}.")
            if change:
                sentences.append(f"Net change over the period is {change}.")
            if note:
                sentences.append("The series peaks mid-way rather than rising throughout.")
            if single and not sentences:
                sentences.append(f"The reported figure is {single}.")
        if not sentences:
            sentences.append("The chart above shows the requested figures.")
        return " ".join(sentences) + " [stub narration: no model loaded]"

    # -- clarify ------------------------------------------------------------
    @staticmethod
    def _clarify(user: str) -> str:
        return (
            "Could you clarify whether you want the reported figures, the "
            "narrative discussion, or both? [stub clarification: no model loaded]"
        )


# ---------------------------------------------------------------------------
# transformers
# ---------------------------------------------------------------------------


@dataclass
class TransformersBackend:
    """A local causal LM via transformers.

    Loaded once and reused. Greedy by default (``temperature=0``) because SQL and
    chart specs are structured outputs where sampling buys nothing and costs
    determinism -- which matters when the same question is asked twice in a demo.
    """

    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    device: str = "auto"
    temperature: float = 0.0
    load_in_4bit: bool = False
    max_new_tokens: int = 512
    trust_remote_code: bool = False
    stats: GenerationStats = field(default_factory=GenerationStats)

    def __post_init__(self) -> None:
        self._model = None
        self._tokenizer = None

    @property
    def name(self) -> str:
        return f"transformers:{self.model_name}"

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "TransformersBackend needs the models extra: pip install -e '.[models]'"
            ) from exc

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        tok = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        # Left padding for generation: with right padding, generated tokens
        # continue after the pads instead of after the prompt.
        tok.padding_side = "left"

        kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if device == "cuda" else torch.float32

        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.load_in_4bit:
            model.to(device)
        model.eval()
        self._model, self._tokenizer, self._device = model, tok, device

    def generate(self, system: str, user: str, max_new_tokens: int | None = None) -> str:
        import torch

        self._load()
        started = time.perf_counter()
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        # Slice off the prompt; decoding the whole sequence would return the
        # system prompt back as part of the answer.
        generated = out[0][inputs["input_ids"].shape[1] :]
        text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        self.stats.record(time.perf_counter() - started, text)
        return text


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


@dataclass
class OllamaBackend:
    """Talks to a running Ollama server over HTTP.

    urllib rather than a client library, for the same reason as the EDGAR client:
    no third-party HTTP dependency.
    """

    model: str = "qwen2.5:7b"
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    timeout: float = 180.0
    stats: GenerationStats = field(default_factory=GenerationStats)

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def generate(self, system: str, user: str, max_new_tokens: int = 512) -> str:
        import urllib.error
        import urllib.request

        started = time.perf_counter()
        payload = json.dumps({
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": max_new_tokens},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()
        request = urllib.request.Request(
            f"{self.host.rstrip('/')}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"could not reach Ollama at {self.host}: {exc.reason}. "
                f"Is `ollama serve` running, and has `ollama pull {self.model}` been done?"
            ) from exc
        text = ((body.get("message") or {}).get("content") or "").strip()
        self.stats.record(time.perf_counter() - started, text)
        return text


def build_backend(kind: str, **kwargs) -> LLMBackend:
    kind = (kind or "stub").lower()
    if kind == "stub":
        return StubBackend()
    if kind == "transformers":
        return TransformersBackend(**kwargs)
    if kind == "ollama":
        return OllamaBackend(**kwargs)
    raise ValueError(f"unknown llm backend {kind!r}; expected stub|transformers|ollama")


def from_settings(settings) -> LLMBackend:
    kind = settings.llm_backend
    if kind == "transformers":
        return TransformersBackend(
            model_name=settings.gen_model,
            device=settings.resolve_device(),
            temperature=settings.gen_temperature,
            max_new_tokens=settings.gen_max_new_tokens,
        )
    if kind == "ollama":
        return OllamaBackend(
            model=settings.gen_model, host=settings.ollama_host,
            temperature=settings.gen_temperature,
        )
    return StubBackend()
