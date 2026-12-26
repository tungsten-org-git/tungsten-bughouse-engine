"""4-instance bughouse match harness.

A match runs two boards concurrently. Four seats exist:

    seat = board * 2 + color   (color: 0 = White, 1 = Black)

Team 0 = seats {0, 3} (White on board 0, Black on board 1)
Team 1 = seats {1, 2} (Black on board 0, White on board 1)

Each seat has an agent object with get_move(match, seat) -> chess.Move | None.
Agents may be coordinated teams (Hero coordinator), independent external UCI or
CECP processes, or in-process scripted bots. Clock accounting uses real
monotonic time; a monitor thread flags any seat whose clock reaches zero.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess

from .clocks import MatchClock
from .rules import (
    apply_bughouse_move,
    board_of_seat,
    board_winner,
    color_of_seat,
    fen_for_engine,
    new_board,
    partner_seat,
)

TEAM_OF_SEAT = {0: 0, 3: 0, 1: 1, 2: 1}


def team_of_seat(seat: int) -> int:
    return TEAM_OF_SEAT[seat]


@dataclass
class MatchSnapshot:
    game_over: bool
    fens: Tuple[str, str]
    boards: List[chess.Board]
    remaining: List[float]
    active: List[Optional[int]]


@dataclass
class LightState:
    game_over: bool
    fens: Tuple[str, str]
    remaining: List[float]
    active: List[Optional[int]]


class Match:
    def __init__(
        self,
        seat_agents: Sequence[Any],
        initial_ms: int = 5000,
        increment_ms: int = 80,
        max_board_plies: int = 240,
        max_wall_s: float = 90.0,
        label: str = "",
    ) -> None:
        if len(seat_agents) != 4:
            raise ValueError("Match needs exactly 4 seat agents (one per seat)")
        self.seat_agents = list(seat_agents)
        self.boards = [new_board(), new_board()]
        self.clock = MatchClock(initial_ms, increment_ms)
        self.max_board_plies = int(max_board_plies)
        self.max_wall_s = float(max_wall_s)
        self.label = label
        self.lock = threading.RLock()
        self._stop_event = threading.Event()
        self.game_over = False
        self.winner_team: Optional[int] = None
        self.winner_seat: Optional[int] = None
        self.reason: str = ""
        self.detail: str = ""
        self.lost_seat: Optional[int] = None
        self.board_plies = [0, 0]
        self.move_log: List[List[str]] = [[], []]
        self.start_time = 0.0
        self.end_time = 0.0
        self.final_remaining: List[float] = [float(initial_ms)] * 4
        self.illegal_moves = 0
        self.timeouts = 0
        self.agent_errors = 0
        self._board_threads: List[threading.Thread] = []
        self._monitor_thread: Optional[threading.Thread] = None
        self._agent_events: Dict[int, float] = {}

    # ------------------------------------------------------------------ queries
    def is_over(self) -> bool:
        return self._stop_event.is_set()

    def team_of_seat(self, seat: int) -> int:
        return team_of_seat(seat)

    def remaining_ms(self, seat: int) -> float:
        with self.lock:
            return max(0.0, self.clock.remaining_ms(seat))

    def snapshot(self) -> MatchSnapshot:
        with self.lock:
            now = time.monotonic()
            fens = (fen_for_engine(self.boards[0]), fen_for_engine(self.boards[1]))
            boards = [b.copy(stack=False) for b in self.boards]
            remaining = [max(0.0, self.clock.remaining_ms(s, now)) for s in range(4)]
            active = list(self.clock.active_seat)
            return MatchSnapshot(
                game_over=self.game_over,
                fens=fens,
                boards=boards,
                remaining=remaining,
                active=active,
            )

    def light_state(self) -> LightState:
        with self.lock:
            now = time.monotonic()
            fens = (fen_for_engine(self.boards[0]), fen_for_engine(self.boards[1]))
            remaining = [max(0.0, self.clock.remaining_ms(s, now)) for s in range(4)]
            active = list(self.clock.active_seat)
            return LightState(
                game_over=self.game_over, fens=fens, remaining=remaining, active=active
            )

    def board_copy(self, board_idx: int) -> chess.Board:
        with self.lock:
            return self.boards[board_idx].copy(stack=False)

    def board_fen(self, board_idx: int) -> str:
        with self.lock:
            return fen_for_engine(self.boards[board_idx])

    def current_fen(self, seat: int) -> str:
        with self.lock:
            return fen_for_engine(self.boards[board_of_seat(seat)])

    # ------------------------------------------------------------------ game end
    def _end_game_locked(
        self,
        winner_team: Optional[int],
        reason: str,
        lost_seat: Optional[int] = None,
        winner_seat: Optional[int] = None,
        detail: str = "",
    ) -> None:
        if self.game_over:
            return
        now = time.monotonic()
        self.final_remaining = [max(0.0, self.clock.remaining_ms(s, now)) for s in range(4)]
        self.game_over = True
        self.winner_team = winner_team
        self.winner_seat = winner_seat
        self.reason = reason
        self.lost_seat = lost_seat
        self.detail = detail
        self.end_time = now
        if reason == "timeout":
            self.timeouts += 1
        elif reason == "illegal_move":
            self.illegal_moves += 1
        elif reason == "agent_error":
            self.agent_errors += 1
        self.clock.stop()
        self._stop_event.set()

    def end_game(
        self,
        winner_team: Optional[int],
        reason: str,
        lost_seat: Optional[int] = None,
        detail: str = "",
    ) -> None:
        with self.lock:
            self._end_game_locked(winner_team, reason, lost_seat=lost_seat, detail=detail)

    # ------------------------------------------------------------------ move apply
    def _apply_move_locked(self, board_idx: int, seat: int, move: chess.Move, now: float) -> None:
        board = self.boards[board_idx]
        if board.turn != color_of_seat(seat):
            self._end_game_locked(
                1 - team_of_seat(seat),
                "illegal_move",
                lost_seat=seat,
                detail=f"seat mismatch on board {board_idx}",
            )
            return
        if not board.is_legal(move):
            self._end_game_locked(
                1 - team_of_seat(seat),
                "illegal_move",
                lost_seat=seat,
                detail=f"illegal move {move.uci()} in {fen_for_engine(board)}",
            )
            return
        before_inc = self.clock.finish_turn(board_idx, seat, now)
        if before_inc <= 0.0:
            # Flag fell before/at the move.
            self.move_log[board_idx].append(move.uci())
            self.board_plies[board_idx] += 1
            self._end_game_locked(
                1 - team_of_seat(seat),
                "timeout",
                lost_seat=seat,
                detail=f"board {board_idx} flag: {before_inc:.1f}ms",
            )
            return
        try:
            apply_bughouse_move(self.boards, board_idx, move)
        except ValueError as exc:
            self._end_game_locked(
                1 - team_of_seat(seat),
                "illegal_move",
                lost_seat=seat,
                detail=str(exc),
            )
            return
        self.move_log[board_idx].append(move.uci())
        self.board_plies[board_idx] += 1
        # Next side to move.
        next_seat = board_idx * 2 + self.boards[board_idx].turn
        self.clock.set_active(board_idx, next_seat, now)
        # Terminal check on this board (checkmate or stalemate both lose).
        res = board_winner(self.boards[board_idx])
        if res is not None:
            winner_color, why = res
            w_seat = board_idx * 2 + winner_color
            self._end_game_locked(
                team_of_seat(w_seat),
                why,
                winner_seat=w_seat,
                detail=f"board {board_idx}",
            )
            return
        if self.board_plies[board_idx] >= self.max_board_plies:
            self._end_game_locked(None, "adjudicated_draw", detail=f"board {board_idx} ply limit")

    # ------------------------------------------------------------------ threads
    def _board_loop(self, board_idx: int) -> None:
        while not self.is_over():
            with self.lock:
                if self.game_over:
                    break
                board = self.boards[board_idx]
                seat = board_idx * 2 + board.turn
                if self.clock.active_seat[board_idx] != seat:
                    self.clock.set_active(board_idx, seat)
            agent = self.seat_agents[seat]
            t0 = time.monotonic()
            try:
                move = agent.get_move(self, seat)
            except Exception as exc:  # agent crash is a loss for that team
                with self.lock:
                    self._end_game_locked(
                        1 - team_of_seat(seat),
                        "agent_error",
                        lost_seat=seat,
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                break
            self._agent_events[seat] = time.monotonic() - t0
            if self.is_over():
                break
            if move is None:
                with self.lock:
                    if not self.game_over:
                        self._end_game_locked(
                            1 - team_of_seat(seat),
                            "illegal_move",
                            lost_seat=seat,
                            detail="agent returned no move",
                        )
                break
            with self.lock:
                if self.game_over:
                    break
                now = time.monotonic()
                self._apply_move_locked(board_idx, seat, move, now)
            # Loop; the next iteration picks up whichever seat is now on move.

    def _monitor_loop(self) -> None:
        while not self.is_over():
            time.sleep(0.004)
            if self.is_over():
                break
            now = time.monotonic()
            with self.lock:
                if self.game_over:
                    break
                for b in (0, 1):
                    seat = self.clock.active_seat[b]
                    if seat is None:
                        continue
                    rem = self.clock.remaining_ms(seat, now)
                    if rem <= 0.0:
                        self._end_game_locked(
                            1 - team_of_seat(seat),
                            "timeout",
                            lost_seat=seat,
                            detail=f"board {b} clock {rem:.1f}ms",
                        )
                        break

    # ------------------------------------------------------------------ run
    def play(self, max_wall_s: Optional[float] = None) -> Dict[str, Any]:
        wall_limit = self.max_wall_s if max_wall_s is None else float(max_wall_s)
        with self.lock:
            self.start_time = time.monotonic()
            self.clock.start(active_seats=[0, 2], now=self.start_time)
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, name=f"match-monitor-{self.label}", daemon=True
        )
        self._board_threads = [
            threading.Thread(
                target=self._board_loop, args=(b,), name=f"match-board{b}-{self.label}", daemon=True
            )
            for b in (0, 1)
        ]
        self._monitor_thread.start()
        for t in self._board_threads:
            t.start()
        try:
            deadline = time.monotonic() + wall_limit
            while not self.is_over():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._stop_event.wait(timeout=min(0.05, remaining))
            if not self.is_over():
                self._end_game_locked(None, "max_wall", detail=f"exceeded {wall_limit:.1f}s")
        finally:
            # Unblock agents (stop searches / sitting loops).
            for a in self.seat_agents:
                fn = getattr(a, "notify_stop", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            for t in self._board_threads:
                t.join(timeout=2.0)
            for a in self.seat_agents:
                fn = getattr(a, "close", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            for t in self._board_threads:
                if t.is_alive():
                    t.join(timeout=1.0)
            if self._monitor_thread is not None:
                self._monitor_thread.join(timeout=1.0)
        return self.result()

    def result(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "label": self.label,
                "winner_team": self.winner_team,
                "winner_seat": self.winner_seat,
                "reason": self.reason,
                "detail": self.detail,
                "lost_seat": self.lost_seat,
                "plies": list(self.board_plies),
                "total_plies": sum(self.board_plies),
                "moves": [list(self.move_log[0]), list(self.move_log[1])],
                "remaining_ms": list(self.final_remaining),
                "wall_ms": max(0.0, (self.end_time - self.start_time) * 1000.0),
                "illegal_moves": self.illegal_moves,
                "timeouts": self.timeouts,
                "agent_errors": self.agent_errors,
                "started_at": self.start_time,
                "ended_at": self.end_time,
            }
