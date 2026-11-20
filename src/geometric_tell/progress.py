"""Progress lines for long runs: "[3/10] <task> (elapsed 2m31s)"."""

import logging
import time

log = logging.getLogger(__name__)


def _elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s"


class Progress:
    """Counts finished items out of `total` and logs the count as each finishes."""

    def __init__(self, task: str, total: int):
        self.task, self.total, self.done = task, total, 0
        self.start = time.monotonic()

    def step(self) -> None:
        self.done += 1
        log.info("[%d/%d] %s (elapsed %s)", self.done, self.total, self.task, self.elapsed())

    def elapsed(self) -> str:
        return _elapsed(time.monotonic() - self.start)
