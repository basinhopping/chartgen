"""chartgen: a question router dispatching to SQL and retrieval specialists.

Importing this package neutralises another user's CUDA MPS server before torch
can be imported. See ``_detach_from_foreign_mps`` below for why that belongs
here rather than in each caller.
"""

from __future__ import annotations

import os
import sys
import tempfile

__version__ = "0.1.0"


def _detach_from_foreign_mps(pipe_dir: str | None = None) -> str | None:
    """Point this process away from a CUDA MPS server it does not own.

    THE FAILURE THIS PREVENTS. The research node runs a root-owned
    ``nvidia-cuda-mps-control`` daemon, and other users start MPS servers under
    it. When one is up, a CUDA client connects to the control pipe in
    ``/tmp/nvidia-mps`` instead of creating its own context. If that server
    belongs to another user, ``torch.cuda.is_available()`` **never returns**. It
    does not raise, it does not time out, it blocks forever, while
    ``nvidia-smi`` reports four idle healthy GPUs. On 2026-11-17 that cost an
    hour and two silently dead runs, and it looked like a hang in our own code.

    WHY THIS LIVES IN ``__init__``. The first fix was an environment variable in
    each launch command. That is a fix every caller has to remember, so the very
    next overnight launch forgot it and both shards stalled. A failure mode this
    quiet, on a node we share, cannot be guarded by remembering. Importing
    chartgen at all is enough to be safe, and anything that imports a chartgen
    module before torch inherits it.

    Compute Mode on these cards is Default, so a non-MPS process runs alongside
    MPS ones. This changes only where OUR client looks. It never signals, stops
    or inspects a daemon owned by someone else: on a shared node you do not
    touch another user's processes.

    Escape hatches, both deliberate:
      * ``CHARTGEN_USE_MPS=1``   leave MPS alone, for using our own MPS server.
      * ``CUDA_MPS_PIPE_DIRECTORY`` already set is respected and not overridden.

    Returns the directory it pointed at, or None if it changed nothing.
    """
    if os.environ.get("CHARTGEN_USE_MPS") == "1":
        return None
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        return None

    # Only act when a foreign pipe directory is actually present. On a laptop
    # or a node without MPS there is nothing to detach from, and setting the
    # variable anyway would be a confusing no-op in every traceback.
    #
    # ``pipe_dir`` is a parameter purely so the tests can point at a temporary
    # directory. Hardcoding "/tmp/nvidia-mps" made two tests pass in a clean
    # container and FAIL on the node, where that directory really does exist,
    # so the suite went red at the exact moment it was being trusted to green
    # light an overnight run. A test whose result depends on whether another
    # user happens to be running MPS is not testing this function.
    default_pipe = pipe_dir or os.environ.get(
        "CHARTGEN_MPS_PIPE_DIR", "/tmp/nvidia-mps")
    if not os.path.exists(default_pipe):
        return None

    # If we own it, it is our own MPS server and opting out would be wrong.
    try:
        if os.stat(default_pipe).st_uid == os.getuid():
            return None
    except (OSError, AttributeError):
        pass

    who = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    target = os.path.join(tempfile.gettempdir(), f"nomps-{who}")
    try:
        os.makedirs(target, exist_ok=True)
    except OSError:
        return None
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = target

    # Warn only when it is already too late to help, so the message appears
    # exactly when it is actionable and never otherwise.
    if "torch" in sys.modules:
        print(
            "chartgen: warning, torch was imported before chartgen, so CUDA may "
            "already be bound to another user's MPS server and could hang. "
            "Import a chartgen module first, or set CUDA_MPS_PIPE_DIRECTORY "
            f"to {target} before starting Python.",
            file=sys.stderr,
        )
    return target


MPS_PIPE_DIRECTORY = _detach_from_foreign_mps()
