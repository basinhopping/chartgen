"""A minimal pytest-compatible runner.

Exists only so the test suite can be executed on a machine where pytest is not
installed. It implements the subset the suite uses: ``approx``, ``raises``,
``mark.parametrize``, ``fixture``, ``importorskip``, and the ``tmp_path``
fixture.

This is scaffolding, not a replacement. On any normal machine run `pytest`.

    python tests/_minirunner.py
"""

from __future__ import annotations

import inspect
import importlib.util
import sys
import tempfile
import traceback
import types
from pathlib import Path


# --------------------------------------------------------------------- shim
class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected, self.rel, self.abs = expected, rel, abs

    def _cmp(self, other) -> bool:
        tol = self.abs if self.abs is not None else max(
            1e-6 * max(abs(float(self.expected)), 1.0),
            (self.rel or 0.0) * abs(float(self.expected)),
        )
        return abs(float(other) - float(self.expected)) <= tol

    def __eq__(self, other):
        try:
            iter(other)
        except TypeError:
            return self._cmp(other)
        exp = list(self.expected)
        got = list(other)
        return len(exp) == len(got) and all(
            _Approx(e, self.rel, self.abs)._cmp(g) for e, g in zip(exp, got)
        )

    def __req__(self, other):
        return self.__eq__(other)

    def __repr__(self):
        return f"approx({self.expected})"


class _Raises:
    def __init__(self, expected):
        self.expected = expected
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected}")
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc
        return True


class Skipped(Exception):
    pass


def _make_pytest_module() -> types.ModuleType:
    mod = types.ModuleType("pytest")

    mod.approx = lambda expected, rel=None, abs=None: _Approx(expected, rel, abs)
    mod.raises = lambda expected, **kw: _Raises(expected)

    def fixture(func=None, **kwargs):
        def wrap(f):
            f.__is_fixture__ = True
            return f
        return wrap(func) if func is not None else wrap

    mod.fixture = fixture

    def importorskip(name, **kwargs):
        try:
            return __import__(name)
        except ImportError:
            raise Skipped(f"{name} not installed")

    mod.importorskip = importorskip

    class _Mark:
        @staticmethod
        def parametrize(argnames, argvalues):
            names = [a.strip() for a in argnames.split(",")]

            def deco(f):
                cases = []
                for values in argvalues:
                    vals = values if isinstance(values, (tuple, list)) else (values,)
                    cases.append(dict(zip(names, vals)))
                f.__parametrize__ = cases
                return f
            return deco

        def __getattr__(self, name):
            # Unknown marks (needs_db, slow, ...) are no-ops here.
            def deco(f=None, **kw):
                return f if f is not None else (lambda g: g)
            return deco

    mod.mark = _Mark()
    mod.skip = lambda reason="": (_ for _ in ()).throw(Skipped(reason))
    mod.Skipped = Skipped
    return mod


# ------------------------------------------------------------------ runner
def run_file(path: Path, pytest_mod) -> tuple[int, int, int, list[str]]:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)

    fixtures = {
        name: obj for name, obj in vars(module).items()
        if callable(obj) and getattr(obj, "__is_fixture__", False)
    }

    passed = failed = skipped = 0
    failures: list[str] = []
    names = [n for n in vars(module) if n.startswith("test_")]

    for name in names:
        func = getattr(module, name)
        if not callable(func):
            continue
        cases = getattr(func, "__parametrize__", [{}])
        for case in cases:
            label = f"{path.name}::{name}"
            if case:
                label += "[" + ",".join(f"{k}={v}" for k, v in case.items()) + "]"
            tmpdirs: list[tempfile.TemporaryDirectory] = []
            try:
                kwargs = dict(case)
                for param in inspect.signature(func).parameters:
                    if param in kwargs:
                        continue
                    if param == "tmp_path":
                        td = tempfile.TemporaryDirectory()
                        tmpdirs.append(td)
                        kwargs[param] = Path(td.name)
                    elif param in fixtures:
                        kwargs[param] = fixtures[param]()
                    else:
                        raise Skipped(f"no fixture {param!r}")
                func(**kwargs)
                passed += 1
                print(f"  .  {label}")
            except Skipped as exc:
                skipped += 1
                print(f"  s  {label}  ({exc})")
            except Exception:
                failed += 1
                tb = traceback.format_exc()
                failures.append(f"{label}\n{tb}")
                print(f"  F  {label}")
            finally:
                for td in tmpdirs:
                    td.cleanup()
    return passed, failed, skipped, failures


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parent / "src"))
    sys.path.insert(0, str(root))

    pytest_mod = _make_pytest_module()
    sys.modules["pytest"] = pytest_mod

    targets = [Path(a) for a in argv[1:]] or sorted(
        p for p in root.glob("test_*.py")
    )

    total_pass = total_fail = total_skip = 0
    all_failures: list[str] = []
    for path in targets:
        print(f"\n{path.name}")
        p, f, s, failures = run_file(path, pytest_mod)
        total_pass += p
        total_fail += f
        total_skip += s
        all_failures.extend(failures)

    print("\n" + "=" * 68)
    print(f"passed {total_pass}   failed {total_fail}   skipped {total_skip}")
    if all_failures:
        print("=" * 68)
        for failure in all_failures:
            print("\n" + failure)
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
