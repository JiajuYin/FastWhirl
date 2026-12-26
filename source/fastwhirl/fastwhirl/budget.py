"""Wall-clock budget checked at safe synchronous iteration boundaries."""

from __future__ import annotations

import math
import time


def positive_hours(value) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("max_hours must be finite and positive")
    return result


def add_wall_budget_args(parser) -> None:
    parser.add_argument(
        "--max_hours",
        type=positive_hours,
        default=12.0,
        help="Cumulative process wall-clock budget in hours (default 12.0); finishes current update and saves before exit",
    )


def resumed_elapsed(payload) -> float:
    state = (payload or {}).get("metadata", {}).get("wall_budget")
    if state is None:
        return 0.0
    elapsed = float(state["elapsed_seconds"])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid checkpoint wall-budget elapsed time")
    return elapsed


class WallClockBudget:
    def __init__(
        self,
        hours: float = 8.0,
        *,
        start: float,
        prior_seconds: float = 0.0,
        clock=time.monotonic,
        sync_max=lambda value: value,
        sync_any=lambda value: value,
    ):
        self.hours = positive_hours(hours)
        self.limit_seconds = self.hours * 3600.0
        if not math.isfinite(prior_seconds) or prior_seconds < 0:
            raise ValueError("Invalid prior wall time")
        self.start = start
        self.prior_seconds = prior_seconds
        self.clock = clock
        self.sync_max = sync_max
        self.sync_any = sync_any
        self.last_elapsed = prior_seconds
        self.stop_reason: str | None = None

    def local_elapsed(self) -> float:
        return self.prior_seconds + max(0.0, self.clock() - self.start)

    def poll(self, completed: int, iteration_limit: int | None = None, stop_requested: bool = False) -> bool:
        self.last_elapsed = max(self.last_elapsed, float(self.sync_max(self.local_elapsed())))
        interrupted = self.sync_any(bool(stop_requested))
        iterations_done = self.sync_any(iteration_limit is not None and completed >= iteration_limit)
        if self.stop_reason is None:
            if self.last_elapsed >= self.limit_seconds:
                self.stop_reason = "wall_time_limit"
            elif interrupted:
                self.stop_reason = "signal"
            elif iterations_done:
                self.stop_reason = "iteration_limit"
        return self.stop_reason is not None

    def state(self) -> dict:
        elapsed = max(self.last_elapsed, self.local_elapsed())
        return dict(
            max_hours=self.hours,
            limit_seconds=self.limit_seconds,
            elapsed_seconds=elapsed,
            remaining_seconds=max(0.0, self.limit_seconds - elapsed),
            prior_seconds=self.prior_seconds,
            stop_reason=self.stop_reason,
            clock_scope="cumulative process wall time including initialization and warmup; offline time excluded",
            stop_boundary="finish current iteration, save latest.pt, then exit",
        )
