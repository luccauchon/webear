"""Rate-limiter : espacement minimal + fenêtre glissante."""
from __future__ import annotations

import logging
import time
from collections import deque

log = logging.getLogger(__name__)


class Pacer:
    def __init__(self, min_interval: float = 0.6, max_requests: int = 60,
                 window: float = 600.0):
        self.min_interval = max(0.0, min_interval)
        self.max_requests = max(1, max_requests)
        self.window = max(1.0, window)
        self._stamps: deque[float] = deque()
        self._last = 0.0

    def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self._stamps and now - self._stamps[0] >= self.window:
                self._stamps.popleft()
            if len(self._stamps) >= self.max_requests:
                pause = self.window - (now - self._stamps[0]) + 0.1
                log.info("Débit atteint (%d req / %.0f s) -> pause %.0f s",
                         self.max_requests, self.window, pause)
                time.sleep(max(pause, 0.1))
                continue
            gap = now - self._last
            if gap < self.min_interval:
                time.sleep(self.min_interval - gap)
            self._last = time.monotonic()
            self._stamps.append(self._last)
            return