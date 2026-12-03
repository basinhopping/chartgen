"""Compatibility shims for library versions.

Small, and each entry says which versions it bridges and what breaks without it.
The point is that a node installs whatever is current, which will not be what
this was developed against, and a silent behaviour change is worse than a loud
failure.

transformers dtype keyword
--------------------------
``from_pretrained`` took ``torch_dtype`` through 4.x. It was deprecated in
favour of ``dtype`` around 4.56 and the old name is gone in 5.x. The two
failure modes are asymmetric, which is why this is a version check rather than
a try/except:

* passing ``torch_dtype`` to 5.x raises TypeError -- loud, easy to diagnose
* passing ``dtype`` to an older 4.x is absorbed by ``**kwargs`` and silently
  ignored, so the model loads in float32 instead of bfloat16. That doubles
  memory and halves throughput with no error at all.

A try/except on TypeError would therefore be fine in one direction and silently
wrong in the other. The version is checked instead.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def transformers_major() -> int:
    """Major version of the installed transformers, or 0 if absent."""
    try:
        import transformers
    except ImportError:
        return 0
    raw = getattr(transformers, "__version__", "0")
    head = raw.split(".", 1)[0]
    return int(head) if head.isdigit() else 0


@lru_cache(maxsize=1)
def dtype_kwarg() -> str:
    """The keyword ``from_pretrained`` wants for the model dtype."""
    return "dtype" if transformers_major() >= 5 else "torch_dtype"


def from_pretrained(loader: Any, model_name: str, dtype: Any = None, **kwargs: Any) -> Any:
    """``loader.from_pretrained`` with the dtype keyword this version accepts.

    ``loader`` is an auto class such as ``AutoModel`` or
    ``AutoModelForCausalLM``. Pass ``dtype=None`` to let transformers choose.
    """
    if dtype is not None:
        kwargs[dtype_kwarg()] = dtype
    return loader.from_pretrained(model_name, **kwargs)


def version_report() -> dict[str, Any]:
    """Installed versions of the libraries whose APIs this project depends on.

    Written into every run record, so a result that will not reproduce can be
    traced to a library change rather than guessed at.
    """
    out: dict[str, Any] = {"dtype_kwarg": dtype_kwarg()}
    for name in ("torch", "transformers", "numpy", "sklearn", "pandas"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "?")
        except ImportError:
            out[name] = None
    return out
