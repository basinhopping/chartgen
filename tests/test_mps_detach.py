"""Importing chartgen must detach from a CUDA MPS server owned by someone else.

WHAT THIS GUARDS. On the shared research node a root-owned
``nvidia-cuda-mps-control`` daemon runs, and other users start MPS servers under
it. With one up, a CUDA client connects to the control pipe in
``/tmp/nvidia-mps`` rather than creating its own context, and if that server
belongs to another user ``torch.cuda.is_available()`` never returns. It does not
raise and it does not time out. It blocks forever while ``nvidia-smi`` shows
idle, healthy GPUs. On 2026-11-17 that burned an hour and killed two runs, and
it presented as a hang in our own code.

The first fix was an environment variable in each launch command, which the next
launch promptly forgot, hanging both shards of an overnight grid. So the
behaviour moved into ``chartgen/__init__`` where no caller has to remember it,
and these tests exist because a silent guard that stops working is worse than no
guard: nothing would fail loudly, the next overnight run would simply hang.

Each test re-imports the package in a subprocess, because the detach runs once
at import time and cannot be re-triggered inside a live interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"

# CHARTGEN_MPS_PIPE_DIR points the check at a sandbox instead of the real
# /tmp/nvidia-mps. Without it these tests pass in a clean container and fail on
# the node, where another user's MPS pipe genuinely exists, so the suite went
# red exactly when it was being trusted to green light an overnight run.
PROBE = """
import json, os, sys
sys.path.insert(0, %r)
import chartgen
print(json.dumps({
    "returned": chartgen.MPS_PIPE_DIRECTORY,
    "env": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
}))
"""


def _run(tmp_root: str, env_extra: dict[str, str] | None = None) -> dict:
    """Import chartgen in a subprocess with TMPDIR pointed at a sandbox."""
    env = dict(os.environ)
    env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    env.pop("CHARTGEN_USE_MPS", None)
    env["TMPDIR"] = tmp_root
    env["USER"] = "testuser"
    # Point the foreign-pipe check at the sandbox, so the result does not
    # depend on whether this machine has a real MPS daemon running.
    env.setdefault("CHARTGEN_MPS_PIPE_DIR",
                   os.path.join(tmp_root, "nvidia-mps"))
    env["PYTHONPATH"] = str(SRC)
    if env_extra:
        env.update(env_extra)
    out = subprocess.run(
        [sys.executable, "-c", PROBE % str(SRC)],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert out.returncode == 0, f"import failed: {out.stderr}"
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_does_nothing_when_no_mps_pipe_exists():
    # A laptop, or a node with no MPS running. Setting the variable anyway
    # would be a confusing no-op in every traceback.
    with tempfile.TemporaryDirectory() as tmp:
        got = _run(tmp)
    assert got["returned"] is None
    assert got["env"] is None


def test_respects_an_already_set_pipe_directory():
    # Someone who set it deliberately, including our own launch scripts, must
    # win over this package.
    with tempfile.TemporaryDirectory() as tmp:
        got = _run(tmp, {"CUDA_MPS_PIPE_DIRECTORY": "/tmp/deliberate"})
    assert got["returned"] is None
    assert got["env"] == "/tmp/deliberate"


def test_opt_out_via_chartgen_use_mps():
    # For the case where we run our OWN MPS server on purpose.
    with tempfile.TemporaryDirectory() as tmp:
        got = _run(tmp, {"CHARTGEN_USE_MPS": "1"})
    assert got["returned"] is None


def test_leaves_our_own_mps_pipe_alone():
    # A pipe directory we own is our own MPS server, and opting out of it would
    # break a deliberate setup. Tested in-process rather than through the
    # subprocess probe, because the ownership branch needs a directory this
    # user actually owns.
    sys.path.insert(0, str(SRC))
    from chartgen import _detach_from_foreign_mps

    with tempfile.TemporaryDirectory() as tmp:
        mine = os.path.join(tmp, "nvidia-mps")
        os.makedirs(mine, exist_ok=True)       # owned by whoever runs the tests
        saved = os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        try:
            assert _detach_from_foreign_mps(mine) is None
        finally:
            if saved is not None:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = saved


def test_detaches_from_a_pipe_directory_owned_by_someone_else():
    # The case that matters on the node: lopes runs the MPS server, kowens5
    # owns /tmp/nvidia-mps, and this process must not route through it.
    sys.path.insert(0, str(SRC))
    from chartgen import _detach_from_foreign_mps

    with tempfile.TemporaryDirectory() as tmp:
        foreign = os.path.join(tmp, "nvidia-mps")
        os.makedirs(foreign, exist_ok=True)
        saved_env = os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
        saved_getuid = os.getuid
        try:
            os.getuid = lambda: 999_999        # pretend we are not the owner
            got = _detach_from_foreign_mps(foreign)
            assert got is not None
            assert os.environ.get("CUDA_MPS_PIPE_DIRECTORY") == got
            assert os.path.isdir(got)
        finally:
            os.getuid = saved_getuid
            os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            if saved_env is not None:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = saved_env


def test_version_still_exported():
    # The detach runs at import; a mistake there would take the package with it.
    sys.path.insert(0, str(SRC))
    import chartgen

    assert chartgen.__version__
    assert hasattr(chartgen, "MPS_PIPE_DIRECTORY")


def test_import_is_cheap_and_does_not_pull_in_torch():
    # This runs before torch by design, so it must not import torch itself,
    # or the ordering it exists to protect is destroyed.
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); import chartgen; "
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", "importing chartgen pulled in torch"
