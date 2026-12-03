"""Runtime settings.

Deliberately stdlib-only. An earlier draft used pydantic-settings, which pulls a
dependency for something a dataclass and ``os.environ`` do in forty lines, and
which would have made ``import chartgen.config`` fail on a machine that has not
installed extras yet. Settings must load everywhere, including inside a test run
with no ``.env`` present.

Precedence, lowest to highest:
    dataclass defaults  <  .env file  <  real environment  <  explicit overrides

Every key is prefixed ``CHARTGEN_`` in the environment.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ENV_PREFIX = "CHARTGEN_"

#: Repository root, resolved from this file rather than the working directory so
#: that scripts, notebooks and pytest all agree on where ``artifacts/`` lives.
REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``.env``: ``KEY=value``, ``#`` comments, blank lines.

    Values are taken literally apart from one layer of surrounding quotes. No
    interpolation, no ``export``; this is a settings file, not a shell script.
    """
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def _coerce(raw: str, target: Any) -> Any:
    """Coerce an environment string to the annotated field type."""
    if target is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if target is int:
        return int(raw)
    if target is float:
        return float(raw)
    if target is Path:
        return Path(raw)
    return raw


@dataclass(frozen=True)
class Settings:
    # ------------------------------------------------------------ database
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_db: str = "chartgen"
    pg_user: str = "chartgen"
    pg_password: str = "chartgen"
    #: The SQL specialist connects as this role. SELECT only; see sql/005_roles.sql.
    pg_ro_user: str = "chartgen_ro"
    pg_ro_password: str = "chartgen_ro"

    # ------------------------------------------------------------ SEC EDGAR
    #: SEC fair-access policy requires an identifying User-Agent with a contact
    #: address. Requests without one are answered 403, not throttled, so this is
    #: not optional. https://www.sec.gov/os/webmaster-faq#developers
    sec_user_agent: str = ""
    #: SEC permits 10 requests/second per IP. Default leaves headroom.
    sec_rate_limit: float = 8.0
    sec_max_retries: int = 4
    sec_timeout: float = 30.0

    # ------------------------------------------------------------ models
    embed_model: str = "BAAI/bge-base-en-v1.5"
    embed_dim: int = 768
    #: bge-base is a 512-token model; chunking must not exceed it.
    embed_max_tokens: int = 512
    chunk_overlap_tokens: int = 64

    #: Decoder whose frozen hidden states feed the router head. Small on purpose:
    #: the latency comparison against a 110M encoder is only meaningful if the
    #: decoder is not twenty times larger.
    router_decoder: str = "Qwen/Qwen2.5-1.5B"
    #: Decoder used for generation: SQL, chart spec, narration, clarification.
    gen_model: str = "Qwen/Qwen2.5-7B-Instruct"

    #: transformers | ollama | stub   (stub is deterministic and needs no weights)
    llm_backend: str = "stub"
    ollama_host: str = "http://localhost:11434"
    gen_max_new_tokens: int = 512
    gen_temperature: float = 0.0

    # ------------------------------------------------------------ runtime
    #: auto | cuda | cpu
    device: str = "auto"
    artifact_dir: Path = field(default_factory=lambda: REPO_ROOT / "artifacts")
    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "data")
    #: Router confidence below this triggers the clarification turn instead of a
    #: guess. Calibration is what makes this number mean anything; see
    #: chartgen.router.calibrate.
    clarify_threshold: float = 0.60
    #: Rows the SQL specialist may return. Charts are unreadable past this and it
    #: bounds a careless SELECT *.
    sql_row_limit: int = 500
    #: Chunks the retrieval specialist pulls before reranking by score.
    retrieval_top_k: int = 8
    random_seed: int = 0

    # ------------------------------------------------------------ construction
    @classmethod
    def load(
        cls,
        env_file: str | Path | None = ".env",
        overrides: dict[str, Any] | None = None,
    ) -> Settings:
        file_env: dict[str, str] = {}
        if env_file is not None:
            path = Path(env_file)
            if not path.is_absolute():
                path = REPO_ROOT / path
            file_env = _parse_env_file(path)

        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            env_key = ENV_PREFIX + f.name.upper()
            # Real environment beats the .env file.
            raw = os.environ.get(env_key, file_env.get(env_key))
            if raw is None or raw == "":
                continue
            # `from __future__ import annotations` makes f.type a string, so the
            # concrete type comes from the _ANNOT table below.
            kwargs[f.name] = _coerce(raw, _ANNOT[f.name])

        if overrides:
            kwargs.update(overrides)
        return cls(**kwargs)

    # ------------------------------------------------------------ derived
    def dsn(self, read_only: bool = False) -> str:
        """libpq connection string. ``read_only`` selects the SELECT-only role."""
        user = self.pg_ro_user if read_only else self.pg_user
        password = self.pg_ro_password if read_only else self.pg_password
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={user} password={password}"
        )

    def resolve_device(self) -> str:
        """Resolve ``auto`` to ``cuda`` when torch reports a usable GPU.

        torch is an optional extra, so a missing import means CPU rather than a
        crash.

        REFUSES to resolve to bare ``cuda`` on a multi-GPU machine when
        ``CUDA_VISIBLE_DEVICES`` is unset. torch then defaults to ``cuda:0``,
        which on a shared node is whichever GPU happens to be numbered first and
        is very unlikely to be the one you claimed.

        Not hypothetical. ``scripts/per_template_errors.py`` was run directly on
        the node with no pinning, loaded Qwen2.5-1.5B onto GPU 0, took 2.82 GiB
        alongside another user's 90 GiB vLLM job and died with OOM. The sweeps
        were never exposed because ``scripts/node/run_shard.sh`` exports
        CUDA_VISIBLE_DEVICES per window -- nothing protected a script run by
        hand, and "remember to pin it" is not a safeguard.

        Guarding here rather than in each script means one check covers every
        entry point, including ones not yet written. A single-GPU machine is
        exempt: device 0 is the only option and there is nothing to get wrong.
        """
        if self.device != "auto":
            return self.device
        try:
            import torch
        except ImportError:
            return "cpu"
        if not torch.cuda.is_available():
            return "cpu"

        import os

        if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
            try:
                visible = int(torch.cuda.device_count())
            except Exception:
                visible = 1
            if visible > 1:
                raise RuntimeError(
                    f"refusing to pick a GPU implicitly: {visible} GPUs are "
                    f"visible and CUDA_VISIBLE_DEVICES is unset, so torch would "
                    f"take cuda:0 regardless of which GPU you meant. On a shared "
                    f"node that is somebody else's job.\n"
                    f"Pin it one of these ways:\n"
                    f"    CUDA_VISIBLE_DEVICES=2 <your command>\n"
                    f"    <script> --gpu 2          (scripts that accept it)\n"
                    f"    CHARTGEN_DEVICE=cpu       (stay off the GPU entirely)"
                )
        return "cuda"

    def ensure_dirs(self) -> None:
        for sub in ("", "router", "runs", "figures", "cache", "predictions"):
            (self.artifact_dir / sub).mkdir(parents=True, exist_ok=True)
        for sub in ("raw", "processed", "cache", "fixtures"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    def require_sec_user_agent(self) -> str:
        """Fail loudly before the first request rather than on a 403 later."""
        ua = self.sec_user_agent.strip()
        if not ua or "@" not in ua:
            raise ValueError(
                "CHARTGEN_SEC_USER_AGENT must be set to 'Name email@example.com'. "
                "The SEC rejects unidentified clients with HTTP 403; see .env.example."
            )
        return ua

    def as_dict(self) -> dict[str, Any]:
        """Serializable view, with secrets masked. Safe to write into a run record."""
        d = asdict(self)
        for k in ("pg_password", "pg_ro_password"):
            if d.get(k):
                d[k] = "***"
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


#: Field name -> concrete type, for `_coerce` under `from __future__ import
#: annotations`, which turns every annotation into a string.
_ANNOT: dict[str, Any] = {
    "pg_host": str, "pg_port": int, "pg_db": str, "pg_user": str, "pg_password": str,
    "pg_ro_user": str, "pg_ro_password": str,
    "sec_user_agent": str, "sec_rate_limit": float, "sec_max_retries": int,
    "sec_timeout": float,
    "embed_model": str, "embed_dim": int, "embed_max_tokens": int,
    "chunk_overlap_tokens": int,
    "router_decoder": str, "gen_model": str,
    "llm_backend": str, "ollama_host": str, "gen_max_new_tokens": int,
    "gen_temperature": float,
    "device": str, "artifact_dir": Path, "data_dir": Path,
    "clarify_threshold": float, "sql_row_limit": int, "retrieval_top_k": int,
    "random_seed": int,
}


_cached: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """Process-wide settings. ``reload=True`` re-reads the environment."""
    global _cached
    if _cached is None or reload:
        _cached = Settings.load()
    return _cached
