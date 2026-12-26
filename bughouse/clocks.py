"""Four-clock bughouse clock model.

Every seat (0..3) has its own clock. A clock runs only while it is that seat's
turn on its board. The Match owns a MatchClock instance and protects it with
the match lock.
"""

from __future__ import annotations

import time
from typing import List, Optional

from .rules import board_of_seat, color_of_seat


class MatchClock:
    def __init__(self, initial_ms: int, increment_ms: int) -> None:
        self.initial_ms = int(initial_ms)
        self.increment_ms = int(increment_ms)
        # Stored remaining time in milliseconds, excluding the currently
        # running turn segment.
        self.remaining: List[float] = [float(initial_ms)] * 4
        # Monotonic timestamp when the current side-to-move's turn started on
        # each board, or None if not started / game over.
        self.turn_start: List[Optional[float]] = [None, None]
        self.running = False
        # Which seat is currently on move on each board (set by Match).
        self.active_seat: List[Optional[int]] = [None, None]
        # Cumulative statistics (milliseconds spent thinking per seat).
        self.used_ms: List[float] = [0.0, 0.0, 0.0, 0.0]

    def start(self, active_seats: Optional[List[int]] = None, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        self.running = True
        if active_seats is None:
            active_seats = [0, 2]  # White on board 0 and board 1
        self.active_seat = [active_seats[0], active_seats[1]]
        # Both boards start with White to move.
        self.turn_start = [now, now]

    def stop(self) -> None:
        self.running = False
        self.turn_start = [None, None]

    def remaining_ms(self, seat: int, now: Optional[float] = None) -> float:
        """Live remaining clock in ms for ``seat``."""
        now = time.monotonic() if now is None else now
        rem = self.remaining[seat]
        b = board_of_seat(seat)
        ts = self.turn_start[b]
        if self.running and ts is not None:
            # Is this seat the side to move on its board? The board whose turn
            # is running has turn_start set; we need to know whose turn it is.
            # The Match sets active_seat[b]; see below.
            if self.active_seat[b] == seat:
                rem -= (now - ts) * 1000.0
        return rem

    def set_active(self, board_idx: int, seat: Optional[int], now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        self.active_seat[board_idx] = seat
        if seat is not None and self.running:
            self.turn_start[board_idx] = now

    def finish_turn(self, board_idx: int, seat: int, now: Optional[float] = None) -> float:
        """Account the elapsed time of ``seat``'s turn. Returns remaining ms
        after subtracting elapsed time but BEFORE adding the increment."""
        now = time.monotonic() if now is None else now
        ts = self.turn_start[board_idx]
        elapsed_ms = 0.0
        if self.running and ts is not None:
            elapsed_ms = max(0.0, (now - ts) * 1000.0)
        self.used_ms[seat] += elapsed_ms
        self.remaining[seat] -= elapsed_ms
        before_inc = self.remaining[seat]
        self.remaining[seat] += self.increment_ms
        self.active_seat[board_idx] = None
        self.turn_start[board_idx] = None
        return before_inc

    def add_time(self, seat: int, ms: float) -> None:
        self.remaining[seat] += ms
