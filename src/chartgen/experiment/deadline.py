"""Timed stop for overnight runs on the shared node.

The node is shared. Runs happen overnight and must be off the GPUs before other
people need them: 08:00 on weekdays, 10:00 at weekends, Pacific. A job that
overruns is worse than one that finishes early, because the cost lands on someone
else.

So the deadline is checked *between* units of work, never in the middle of one.
A sweep stops cleanly at a run boundary with every completed run already written
to the registry; it does not get killed mid-write and leave a half-serialised
record behind. ``scripts/node/deadline_guard.sh`` is the belt to this braces: it
hard-stops the process group if the Python-level check is somehow never reached.

Deliberately not implemented as a SIGALRM or a thread. A signal can land inside
a file write, and the whole point is that nothing is left corrupt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

DEFAULT_TZ = "America/Los_Angeles"
#: Monday=0 .. Sunday=6. Saturday and Sunday get the later cutoff.
WEEKEND = {5, 6}


class DeadlineExceeded(RuntimeError):
    """Raised by ``Deadline.check`` when the cutoff has passed."""


@dataclass
class Deadline:
    stop_at: datetime
    tz: str = DEFAULT_TZ
    reason: str = ""

    # ------------------------------------------------------------- builders
    @classmethod
    def from_policy(
        cls,
        weekday_hour: int = 8,
        weekend_hour: int = 10,
        minute: int = 0,
        tz: str = DEFAULT_TZ,
        now: datetime | None = None,
    ) -> Deadline:
        """Next cutoff under the shared-node policy.

        The cutoff is chosen by the weekday *of the cutoff itself*, not of right
        now, which is the distinction that matters when a run starts at 02:00
        Saturday: the relevant rule is Saturday's 10:00, and a run starting
        02:00 Monday must stop at Monday 08:00.
        """
        zone = ZoneInfo(tz)
        current = (now or datetime.now(zone)).astimezone(zone)

        candidate = current
        for _ in range(8):
            hour = weekend_hour if candidate.weekday() in WEEKEND else weekday_hour
            stop = datetime.combine(candidate.date(), time(hour, minute), tzinfo=zone)
            if stop > current:
                return cls(
                    stop_at=stop,
                    tz=tz,
                    reason=(
                        f"shared-node policy: "
                        f"{'weekend' if candidate.weekday() in WEEKEND else 'weekday'} "
                        f"cutoff {hour:02d}:{minute:02d} {tz}"
                    ),
                )
            candidate = candidate + timedelta(days=1)
        raise RuntimeError("could not resolve a future cutoff")  # pragma: no cover

    @classmethod
    def from_env(cls, tz: str = DEFAULT_TZ) -> Deadline | None:
        """Build from the environment, for the shell launchers.

        ``CHARTGEN_STOP_AT``      absolute ISO-8601 time, wins over everything
        ``CHARTGEN_MAX_HOURS``    relative budget in hours
        ``CHARTGEN_NO_DEADLINE``  set to 1 to disable (for a laptop run)

        Returns None when no deadline applies, so the caller can treat "no
        deadline" and "deadline" uniformly via ``Deadline.check``.
        """
        if os.environ.get("CHARTGEN_NO_DEADLINE", "").strip() in {"1", "true", "yes"}:
            return None
        raw = os.environ.get("CHARTGEN_STOP_AT", "").strip()
        if raw:
            stamp = datetime.fromisoformat(raw)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=ZoneInfo(tz))
            return cls(stop_at=stamp, tz=tz, reason="CHARTGEN_STOP_AT")
        hours = os.environ.get("CHARTGEN_MAX_HOURS", "").strip()
        if hours:
            return cls(
                stop_at=datetime.now(ZoneInfo(tz)) + timedelta(hours=float(hours)),
                tz=tz,
                reason=f"CHARTGEN_MAX_HOURS={hours}",
            )
        return cls.from_policy(tz=tz)

    # --------------------------------------------------------------- queries
    def now(self) -> datetime:
        return datetime.now(ZoneInfo(self.tz))

    def remaining(self) -> timedelta:
        return self.stop_at - self.now()

    def remaining_seconds(self) -> float:
        return max(0.0, self.remaining().total_seconds())

    def expired(self) -> bool:
        return self.now() >= self.stop_at

    def would_exceed(self, estimated_seconds: float, safety_factor: float = 1.15) -> bool:
        """Whether a unit of work of this length should be started at all.

        The safety factor exists because a run that takes 15% longer than the
        last one is normal and should not be the thing that overruns the cutoff.
        """
        return estimated_seconds * safety_factor > self.remaining_seconds()

    def check(self, note: str = "") -> None:
        if self.expired():
            raise DeadlineExceeded(
                f"stopping: cutoff {self.stop_at.isoformat(timespec='seconds')} passed"
                f" ({self.reason})" + (f" [{note}]" if note else "")
            )

    def describe(self) -> str:
        rem = self.remaining()
        if rem.total_seconds() <= 0:
            return f"deadline PASSED at {self.stop_at.isoformat(timespec='seconds')}"
        hours, rest = divmod(int(rem.total_seconds()), 3600)
        minutes = rest // 60
        return (
            f"stop at {self.stop_at.isoformat(timespec='seconds')} "
            f"({hours}h{minutes:02d}m remaining) -- {self.reason}"
        )

    def to_dict(self) -> dict:
        return {
            "stop_at": self.stop_at.isoformat(timespec="seconds"),
            "tz": self.tz,
            "reason": self.reason,
            "remaining_seconds": round(self.remaining_seconds(), 1),
        }


def check(deadline: Deadline | None, note: str = "") -> None:
    """Null-safe check, so callers need no branch."""
    if deadline is not None:
        deadline.check(note)
