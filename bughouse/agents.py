"""Seat agents for the bughouse match harness.

All agents implement:
    get_move(match, seat) -> Optional[chess.Move]
    notify_stop()         -> optional, called when the match ends
    close()               -> optional, releases processes

Agent families:
* External UCI engine process (Fairy-Stockfish or any UCI bughouse engine).
* External CECP/XBoard engine process (with optional partner ptell relay).
* Scripted in-process bots: noisy policy, hyper-aggressive material dumper,
  patient staller, human-style proxy (FSF-backed tactical attacker) and a
  flat Monte-Carlo (MCTS-lite) bot.
"""

from __future__ import annotations

import os
import queue
import random
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import chess

from .coordinator import EngineSettings
from .rules import (
    CAPTURABLE_PIECE_TYPES,
    PIECE_LETTERS,
    PIECE_VALUES,
    apply_bughouse_move,
    attack_pressure_on_king,
    board_of_seat,
    capture_info,
    color_of_seat,
    fen_for_engine,
    legal_uci_list,
    material_value,
    opponent_seat,
    opposing_partner_seat,
    partner_seat,
    simulate_move_for_exposure,
    uci_to_legal,
)
from .uci_engine import Candidate, UCIEngine, candidate_legal_moves

DEFAULT_ENGINE = "engine/fairy-stockfish"
DEFAULT_NNUE = "engine/bughouse-cd8cceab93fe.nnue"


# ===========================================================================
# External UCI opponent
# ===========================================================================
@dataclass
class UCIOpponentConfig:
    name: str = "fsf-uci"
    engine_path: str = DEFAULT_ENGINE
    nnue_path: Optional[str] = DEFAULT_NNUE
    variant: str = "bughouse"
    threads: int = 1
    hash_mb: int = 16
    multipv: int = 1
    options: Dict[str, object] = field(default_factory=dict)
    # mode: "nodes", "clock", or "movetime"
    mode: str = "nodes"
    nodes: int = 3000
    movetime_ms: int = 50
    skill_level: Optional[int] = None


class ExternalUCIAgent:
    def __init__(self, cfg: UCIOpponentConfig, seat: int) -> None:
        self.cfg = cfg
        self.seat = seat
        self.name = cfg.name
        opts: Dict[str, object] = dict(cfg.options)
        if cfg.skill_level is not None:
            opts["Skill Level"] = int(cfg.skill_level)
        self.engine = UCIEngine(
            engine_path=cfg.engine_path,
            nnue_path=cfg.nnue_path,
            variant=cfg.variant,
            threads=cfg.threads,
            hash_mb=cfg.hash_mb,
            multi_pv=max(1, cfg.multipv),
            extra_options=opts,
            name=f"{cfg.name}-seat{seat}",
        )
        self.fallbacks = 0

    def notify_stop(self) -> None:
        return None

    def close(self) -> None:
        self.engine.close()

    def _go_tokens(self, match, seat: int) -> List[str]:
        cfg = self.cfg
        if cfg.mode == "nodes":
            return ["nodes", str(int(cfg.nodes))]
        if cfg.mode == "movetime":
            return ["movetime", str(int(cfg.movetime_ms))]
        # Clock-based UCI time management. Board-local clocks from the match.
        live = match.light_state()
        b = board_of_seat(seat)
        w_seat = b * 2 + chess.WHITE
        b_seat = b * 2 + chess.BLACK
        wtime = max(10, int(live.remaining[w_seat]))
        btime = max(10, int(live.remaining[b_seat]))
        inc = int(match.clock.increment_ms)
        return ["wtime", str(wtime), "btime", str(btime), "winc", str(inc), "binc", str(inc)]

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        board = match.board_copy(board_of_seat(seat))
        fen = fen_for_engine(board)
        if not any(board.generate_legal_moves()):
            return None
        remaining = match.remaining_ms(seat)
        timeout_s = max(0.05, min(remaining / 1000.0 + 0.05, 4.0))
        go_tokens = self._go_tokens(match, seat)
        res = self.engine.search(
            fen,
            multipv=max(1, self.cfg.multipv),
            go_tokens=go_tokens,
            timeout_s=timeout_s,
            cancel_check=match.is_over,
        )
        if match.is_over():
            return None
        m = uci_to_legal(board, res.bestmove or "")
        if m is not None:
            return m
        # FSF can return a virtual-drop evasion when in check in bughouse.
        # Re-query with searchmoves restricted to legal moves.
        legal = legal_uci_list(board)
        if not legal:
            return None
        res2 = self.engine.search(
            fen,
            multipv=1,
            go_tokens=go_tokens + ["searchmoves"] + legal,
            timeout_s=timeout_s,
            cancel_check=match.is_over,
        )
        if match.is_over():
            return None
        m = uci_to_legal(board, res2.bestmove or "")
        if m is not None:
            return m
        # Last-resort legal fallback (counted, so gauntlet stats expose it).
        self.fallbacks += 1
        return chess.Move.from_uci(legal[0])


# ===========================================================================
# External CECP / XBoard opponent
# ===========================================================================
class CECPProcess:
    """Small XBoard/CECP subprocess wrapper with non-blocking line reading."""

    def __init__(self, engine_path: str, name: str = "cecp") -> None:
        self.engine_path = os.path.abspath(engine_path)
        self.name = name
        self._proc = subprocess.Popen(
            [self.engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            close_fds=True,
        )
        self._inbox: "queue.Queue[Optional[str]]" = queue.Queue()
        self._write_lock = threading.Lock()
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._inbox.put(line.rstrip("\r\n"))
        except (ValueError, OSError):
            pass
        finally:
            self._inbox.put(None)

    def send(self, line: str) -> None:
        with self._write_lock:
            if self._closed or self._proc.stdin is None:
                return
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    def read_until(
        self,
        predicate: Callable[[str], bool],
        timeout_s: float,
        cancel_check: Optional[Callable[[], bool]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Optional[str]:
        deadline = time.monotonic() + timeout_s
        while True:
            if cancel_check is not None and cancel_check():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                line = self._inbox.get(timeout=min(0.01, remaining))
            except queue.Empty:
                if self._proc.poll() is not None:
                    return None
                continue
            if line is None:
                return None
            if on_line is not None:
                on_line(line)
            if predicate(line):
                return line

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        try:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self._reader.join(timeout=1.0)


class CECPTeamLink:
    """Relay between two CECP partner engines (bughouse ptell forwarding)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.procs: Dict[int, CECPProcess] = {}

    def attach(self, seat: int, proc: CECPProcess) -> None:
        with self.lock:
            self.procs[seat] = proc

    def forward_ptell(self, from_seat: int, message: str) -> None:
        to_seat = partner_seat(from_seat)
        with self.lock:
            proc = self.procs.get(to_seat)
        if proc is not None:
            proc.send(f"ptell {message}")


class ExternalCECPAgent:
    def __init__(
        self,
        engine_path: str,
        seat: int,
        name: str = "cecp",
        link: Optional[CECPTeamLink] = None,
        own_time_cs_offset: int = 0,
    ) -> None:
        self.name = name
        self.seat = seat
        self.link = link
        self.proc = CECPProcess(engine_path, name=f"{name}-seat{seat}")
        self._fallbacks = 0
        self._own_offset = own_time_cs_offset
        if self.link is not None:
            self.link.attach(seat, self.proc)
        # Handshake.
        self.proc.send("xboard")
        self.proc.send("protover 2")
        self.proc.send("variant bughouse")
        self.proc.send("new")
        if self.link is not None:
            self.proc.send("partner 1")
        time.sleep(0.05)
        # Drain initial feature lines briefly.
        self.proc.read_until(lambda s: False, timeout_s=0.05)

    def notify_stop(self) -> None:
        return None

    def close(self) -> None:
        self.proc.close()

    def _on_line(self, line: str) -> None:
        s = line.strip()
        if s.startswith("tellics ptell "):
            msg = s[len("tellics ptell ") :].strip()
            if self.link is not None:
                self.link.forward_ptell(self.seat, msg)
        elif s.startswith("tellics "):
            pass
        elif s.startswith("ping "):
            self.proc.send("pong " + s.split(None, 1)[1])
        elif s.startswith("pong "):
            pass

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        b_idx = board_of_seat(seat)
        board = match.board_copy(b_idx)
        fen = fen_for_engine(board)
        if not any(board.generate_legal_moves()):
            return None
        live = match.light_state()
        own_ms = max(10.0, live.remaining[seat] - self._own_offset)
        opp_ms = max(10.0, live.remaining[opponent_seat(seat)])
        own_cs = int(own_ms / 10.0)
        opp_cs = int(opp_ms / 10.0)
        self.proc.send("force")
        self.proc.send(f"setboard {fen}")
        self.proc.send(f"time {own_cs}")
        self.proc.send(f"otim {opp_cs}")
        self.proc.send("go")
        # FSF's XBoard bughouse search can wait for partner signals when its
        # PV is a virtual drop or when partner logic marks it as virtually
        # winning. Tell the engine 'fast' so virtual drops resolve to real
        # moves, and after a bounded think slice send 'ptell go' to itself so
        # partner-stall logic cannot burn its whole clock.
        self.proc.send("ptell fast")
        timeout_s = max(0.05, min(own_ms / 1000.0 + 0.05, 4.0))
        force_after_s = min(max(own_ms * 0.20 / 1000.0, 0.02), 0.30)
        move_line = self.proc.read_until(
            lambda s: s.startswith("move ") or s.startswith("Illegal move") or s.startswith("resign"),
            timeout_s=force_after_s,
            cancel_check=match.is_over,
            on_line=self._on_line,
        )
        if move_line is None and not match.is_over():
            self.proc.send("ptell go")
            move_line = self.proc.read_until(
                lambda s: s.startswith("move ") or s.startswith("Illegal move") or s.startswith("resign"),
                timeout_s=max(0.02, timeout_s - force_after_s),
                cancel_check=match.is_over,
                on_line=self._on_line,
            )
        if match.is_over():
            return None
        uci = ""
        if move_line is not None and move_line.startswith("move "):
            parts = move_line.split()
            if len(parts) >= 2:
                uci = parts[1]
        m = uci_to_legal(board, uci)
        if m is not None:
            return m
        # Try to recover once: force a move now and wait briefly.
        self.proc.send("?")
        line2 = self.proc.read_until(
            lambda s: s.startswith("move "),
            timeout_s=0.15,
            cancel_check=match.is_over,
            on_line=self._on_line,
        )
        if match.is_over():
            return None
        if line2 is not None:
            parts = line2.split()
            if len(parts) >= 2:
                m = uci_to_legal(board, parts[1])
                if m is not None:
                    return m
        legal = legal_uci_list(board)
        if not legal:
            return None
        self._fallbacks += 1
        return chess.Move.from_uci(legal[0])


# ===========================================================================
# Scripted team shared brain
# ===========================================================================
class ScriptedBrain:
    def __init__(self, seed: int = 1, name: str = "scripted") -> None:
        self.name = name
        self.seed = seed
        self.lock = threading.Lock()
        self.base_rng = random.Random(seed)
        self.requests: Dict[int, Optional[int]] = {}
        self.mode: Dict[int, Tuple[str, float]] = {}
        self.rngs: Dict[int, random.Random] = {}

    def rng_for(self, seat: int) -> random.Random:
        with self.lock:
            r = self.rngs.get(seat)
            if r is None:
                r = random.Random(self.base_rng.randrange(1 << 30) ^ (seat * 7919))
                self.rngs[seat] = r
            return r

    def set_request(self, seat: int, piece_type: Optional[int]) -> None:
        with self.lock:
            self.requests[seat] = piece_type

    def get_request(self, seat: int) -> Optional[int]:
        with self.lock:
            return self.requests.get(seat)

    def set_mode(self, seat: int, mode: str, duration_s: float) -> None:
        with self.lock:
            self.mode[seat] = (mode, time.monotonic() + duration_s)

    def get_mode(self, seat: int) -> str:
        with self.lock:
            v = self.mode.get(seat)
            if v is None:
                return "normal"
            mode, expiry = v
            if time.monotonic() > expiry:
                self.mode.pop(seat, None)
                return "normal"
            return mode


def partner_material_advantage(match, seat: int) -> int:
    """Static material advantage for our team on the partner board (cp)."""
    p_seat = partner_seat(seat)
    board = match.board_copy(board_of_seat(p_seat))
    color = color_of_seat(p_seat)
    return material_value(board, color) - material_value(board, not color)


def _check_and_mate_after(board: chess.Board, move: chess.Move) -> Tuple[bool, bool]:
    """Return (gives_check, gives_mate) after a legal move."""
    b = board.copy(stack=False)
    b.push(move)
    if not b.is_check():
        return False, False
    return True, (not any(b.generate_legal_moves()))


def _enemy_king_zone_bonus(board: chess.Board, move: chess.Move, piece_value: int) -> float:
    """Bonus for dropping/attacking near the enemy king (fast, no push)."""
    enemy = not board.turn
    ksq = board.king(enemy)
    if ksq is None:
        return 0.0
    if move.drop:
        d = chess.square_distance(move.to_square, ksq)
        return max(0, 4 - d) * 18.0 + piece_value * 0.05
    # Normal move: distance from destination to enemy king.
    d = chess.square_distance(move.to_square, ksq)
    return max(0, 3 - d) * 8.0


def _move_heuristic(
    board: chess.Board,
    move: chess.Move,
    rng: random.Random,
    noise_cp: float,
    capture_mult: float = 1.0,
    check_bonus: float = 30.0,
    drop_bonus: float = 25.0,
    request_type: Optional[int] = None,
    request_bonus: float = 0.0,
    attack_mult: float = 0.0,
    test_mate: bool = True,
) -> float:
    """Fast hand-crafted move value used by scripted bots."""
    score = 0.0
    if move.drop:
        score += drop_bonus + 0.15 * PIECE_VALUES[move.drop]
        score += _enemy_king_zone_bonus(board, move, PIECE_VALUES[move.drop])
        if move.drop == chess.PAWN:
            # Pawn drops on the 7th/2nd rank are strong.
            rank = chess.square_rank(move.to_square)
            if rank in (1, 6):
                score += 35.0
    else:
        cap = capture_info(board, move)
        if cap is not None:
            score += capture_mult * PIECE_VALUES[cap.transfer_type]
            if request_type is not None and cap.transfer_type == request_type:
                score += request_bonus
        if move.promotion:
            score += 0.9 * (PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN])
        score += _enemy_king_zone_bonus(board, move, 0) * attack_mult
        # Encourage central pawn pushes / piece development slightly.
        rank = chess.square_rank(move.to_square)
        if board.turn == chess.WHITE:
            score += 0.8 * rank
        else:
            score += 0.8 * (7 - rank)
    check, mate = _check_and_mate_after(board, move) if test_mate else (False, False)
    if check:
        score += check_bonus
    if mate:
        score += 10000.0
    if noise_cp > 0:
        score += rng.gauss(0.0, noise_cp)
    return score


class ScriptedSeatAgent:
    """Common base for in-process scripted seat agents."""

    def __init__(self, brain: ScriptedBrain, seat: int) -> None:
        self.brain = brain
        self.seat = seat
        self.name = brain.name

    def notify_stop(self) -> None:
        return None

    def close(self) -> None:
        return None

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        raise NotImplementedError

    def _partner_danger(self, match, seat: int) -> bool:
        return partner_material_advantage(match, seat) <= -100

    def _can_satisfy_request(self, board: chess.Board, request: Optional[int]) -> Optional[chess.Move]:
        if request is None:
            return None
        best: Optional[Tuple[float, chess.Move]] = None
        for m in board.generate_legal_moves():
            cap = capture_info(board, m)
            if cap is not None and cap.transfer_type == request:
                val = float(PIECE_VALUES[cap.transfer_type])
                if best is None or val > best[0]:
                    best = (val, m)
        return best[1] if best else None


class NoisyPolicyAgent(ScriptedSeatAgent):
    """Randomized / noisy policy bot."""

    def __init__(
        self,
        brain: ScriptedBrain,
        seat: int,
        noise_cp: float = 140.0,
        random_prob: float = 0.06,
    ) -> None:
        super().__init__(brain, seat)
        self.noise_cp = noise_cp
        self.random_prob = random_prob

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        board = match.board_copy(board_of_seat(seat))
        legal = list(board.generate_legal_moves())
        if not legal:
            return None
        rng = self.brain.rng_for(seat)
        if rng.random() < self.random_prob:
            return rng.choice(legal)
        noise = self.noise_cp
        if match.remaining_ms(seat) < 600:
            noise *= 0.5
        best_score = None
        best_move = legal[0]
        for m in legal:
            s = _move_heuristic(board, m, rng, noise, capture_mult=1.2, check_bonus=35.0, drop_bonus=25.0)
            if best_score is None or s > best_score:
                best_score = s
                best_move = m
        return best_move


class MaterialDumperAgent(ScriptedSeatAgent):
    """Hyper-aggressive material-dumping bot.

    Always captures, checks and dumps strong pieces onto the enemy king. It
    ignores its own exposure and aggressively requests pieces from its partner.
    """

    def __init__(self, brain: ScriptedBrain, seat: int) -> None:
        super().__init__(brain, seat)

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        board = match.board_copy(board_of_seat(seat))
        legal = list(board.generate_legal_moves())
        if not legal:
            return None
        rng = self.brain.rng_for(seat)
        # Aggressive piece request every turn.
        req_choices = [chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.PAWN]
        req_weights = [4, 3, 3, 2, 1]
        request = rng.choices(req_choices, weights=req_weights, k=1)[0]
        self.brain.set_request(seat, request)
        partner_req = self.brain.get_request(partner_seat(seat))
        noise = 35.0 if match.remaining_ms(seat) > 500 else 5.0
        best_score = None
        best_move = legal[0]
        for m in legal:
            s = _move_heuristic(
                board,
                m,
                rng,
                noise_cp=0.0,
                capture_mult=3.0,
                check_bonus=70.0,
                drop_bonus=55.0,
                request_type=partner_req,
                request_bonus=900.0 if partner_req is not None else 0.0,
                attack_mult=1.5,
                test_mate=True,
            )
            # Prefer dumping pieces onto the board, especially strong ones.
            if m.drop:
                s += 40.0 + 0.3 * PIECE_VALUES[m.drop]
            if noise > 0:
                s += rng.gauss(0.0, noise)
            if best_score is None or s > best_score:
                best_score = s
                best_move = m
        return best_move


class PatientStallerAgent(ScriptedSeatAgent):
    """Patient stalling bot: low-noise policy that sits while its partner is
    doing well or ahead on the clock, and releases for piece requests or clock
    safety."""

    def __init__(self, brain: ScriptedBrain, seat: int, noise_cp: float = 40.0) -> None:
        super().__init__(brain, seat)
        self.noise_cp = noise_cp

    def _pick(self, board: chess.Board, rng: random.Random, partner_req: Optional[int], noise: float) -> chess.Move:
        legal = list(board.generate_legal_moves())
        best_score = None
        best_move = legal[0]
        for m in legal:
            s = _move_heuristic(
                board,
                m,
                rng,
                noise_cp=noise,
                capture_mult=1.3,
                check_bonus=40.0,
                drop_bonus=30.0,
                request_type=partner_req,
                request_bonus=180.0 if partner_req is not None else 0.0,
                test_mate=noise > 0,
            )
            if best_score is None or s > best_score:
                best_score = s
                best_move = m
        return best_move

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        w = 0.0
        if match.is_over():
            return None
        snap = match.snapshot()
        board = snap.boards[board_of_seat(seat)]
        if not any(board.generate_legal_moves()):
            return None
        rng = self.brain.rng_for(seat)
        own_clock = snap.remaining[seat]
        partner_req = self.brain.get_request(partner_seat(seat))
        # Occasionally request a piece when behind.
        if partner_material_advantage(match, seat) < 0 or rng.random() < 0.25:
            self.brain.set_request(seat, rng.choice([chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.BISHOP]))
        noise = self.noise_cp if own_clock > 600 else 10.0
        best = self._pick(board, rng, partner_req, noise)
        # Sit decision.
        rem_own = own_clock
        rem_opp_partner = snap.remaining[opposing_partner_seat(seat)]
        rem_partner = snap.remaining[partner_seat(seat)]
        margin = rem_own - rem_opp_partner
        partner_adv = partner_material_advantage(match, seat)
        partner_ahead = (rem_partner - rem_opp_partner) >= 600.0
        can_sit = (
            rem_own > 700.0
            and margin > 300.0
            and (partner_adv >= 0 or partner_ahead)
            and not self._partner_danger(match, seat)
        )
        if not can_sit:
            return best
        sit_budget = rng.uniform(150.0, 700.0)
        t0 = time.monotonic()
        while not match.is_over():
            time.sleep(0.01)
            if match.is_over():
                return None
            live = match.light_state()
            rem_own = live.remaining[seat]
            rem_opp_partner = live.remaining[opposing_partner_seat(seat)]
            rem_partner = live.remaining[partner_seat(seat)]
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if elapsed_ms >= sit_budget:
                break
            if rem_own <= 500.0 or (rem_own - rem_opp_partner) <= 250.0:
                break
            # Release immediately if partner requested a piece we can capture now.
            req = self.brain.get_request(partner_seat(seat))
            rescue = self._can_satisfy_request(board, req)
            if rescue is not None and self._partner_danger(match, seat):
                return rescue
            partner_adv_now = partner_material_advantage(match, seat)
            if partner_adv_now <= -80 or (rem_partner - rem_opp_partner) <= 0:
                break
        return best


class HumanProxyAgent(ScriptedSeatAgent):
    """Top-human proxy opponent.

    * FSF shallow MultiPV core for tactical accuracy.
    * Aggressive drops/checks/captures, accepts sharp sacrifices to feed the
      partner, and requests pieces from the partner every turn.
    * Realistic human stall/release reactions and sudden tempo swings, plus
      fast time-scramble play when clocks are low.
    """

    def __init__(
        self,
        brain: ScriptedBrain,
        seat: int,
        engine_path: str = DEFAULT_ENGINE,
        nnue_path: Optional[str] = DEFAULT_NNUE,
        hash_mb: int = 16,
        name: str = "human-proxy",
        swing_prob: float = 0.10,
        base_noise: float = 25.0,
        capture_bias: float = 0.45,
        stall_scale: float = 1.0,
    ) -> None:
        super().__init__(brain, seat)
        self.name = name
        self.swing_prob = swing_prob
        self.base_noise = base_noise
        self.capture_bias = capture_bias
        self.stall_scale = stall_scale
        self.engine = UCIEngine(
            engine_path=engine_path,
            nnue_path=nnue_path,
            variant="bughouse",
            threads=1,
            hash_mb=hash_mb,
            multi_pv=4,
            name=f"{name}-seat{seat}",
        )

    def close(self) -> None:
        self.engine.close()

    def _choose_request(self, board: chess.Board, rng: random.Random, mode: str) -> int:
        # Aggressive piece requests: prefer attackers for mating attacks.
        if mode == "attack":
            return rng.choice([chess.QUEEN, chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.KNIGHT, chess.BISHOP])
        # Otherwise ask for what our pocket lacks.
        pocket = board.pockets[board.turn]
        if pocket.count(chess.QUEEN) == 0 and rng.random() < 0.5:
            return chess.QUEEN
        if pocket.count(chess.ROOK) == 0 and rng.random() < 0.5:
            return chess.ROOK
        return rng.choice([chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.PAWN])

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        snap = match.snapshot()
        board = snap.boards[board_of_seat(seat)]
        fen = snap.fens[board_of_seat(seat)]
        if not any(board.generate_legal_moves()):
            return None
        rng = self.brain.rng_for(seat)
        rem_own = snap.remaining[seat]
        rem_opp_partner = snap.remaining[opposing_partner_seat(seat)]
        rem_partner = snap.remaining[partner_seat(seat)]
        partner_req = self.brain.get_request(partner_seat(seat))
        partner_adv = partner_material_advantage(match, seat)
        partner_danger = partner_adv <= -120

        # Sudden tempo swings.
        mode = self.brain.get_mode(seat)
        if mode == "normal" and rng.random() < self.swing_prob:
            mode = rng.choice(["attack", "safety"])
            self.brain.set_mode(seat, mode, rng.uniform(1.0, 4.0))
        elif mode != "normal" and rng.random() < self.swing_prob:
            self.brain.set_mode(seat, "normal", 0.0)
            mode = "normal"

        # Aggressive piece request every turn.
        self.brain.set_request(seat, self._choose_request(board, rng, mode))

        scramble = rem_own < 700.0 or rem_opp_partner < 500.0
        if scramble:
            nodes = 350
            mpv = 1
        elif mode == "attack":
            nodes = 1500
            mpv = 4
        else:
            nodes = 2200 if rem_own > 1200 else 800
            mpv = 4
        timeout_s = max(0.02, min((rem_own - 80.0) / 1000.0, 0.4))
        res = self.engine.search(
            fen, nodes=nodes, multipv=mpv, timeout_s=timeout_s, cancel_check=match.is_over
        )
        if match.is_over():
            return None
        legal = candidate_legal_moves(board, res.candidates)
        if not legal:
            llist = legal_uci_list(board)
            if llist:
                res = self.engine.search(
                    fen,
                    nodes=max(400, nodes),
                    multipv=min(mpv, len(llist)),
                    searchmoves=llist,
                    timeout_s=timeout_s,
                    cancel_check=match.is_over,
                )
                legal = candidate_legal_moves(board, res.candidates)
        if match.is_over():
            return None
        if not legal:
            return next(board.generate_legal_moves(), None)
        best_single = max(c.cp for c, _ in legal)
        window = 420.0 if mode == "attack" else 260.0
        cands = [(c, m) for c, m in legal if c.cp >= best_single - window]
        if not cands:
            cands = legal
        scored: List[Tuple[float, chess.Move]] = []
        tempo_noise = 90.0 if mode == "attack" else self.base_noise
        for c, m in cands:
            cap_mult = 0.85 if mode == "attack" else self.capture_bias
            s = 0.65 * c.cp
            cap = capture_info(board, m)
            if cap is not None:
                s += cap_mult * PIECE_VALUES[cap.transfer_type]
                if partner_req is not None and cap.transfer_type == partner_req:
                    s += 260.0
            if m.drop:
                s += 45.0 + _enemy_king_zone_bonus(board, m, PIECE_VALUES[m.drop])
            gives_check, gives_mate = _check_and_mate_after(board, m)
            if gives_check:
                s += 70.0 if mode == "attack" else 40.0
            if gives_mate:
                scored.append((1e9, m))
                break
            if gives_check and mode == "attack":
                s += 30.0
            s += rng.gauss(0.0, tempo_noise)
            scored.append((s, m))
        if not scored:
            return best_single_candidate_move_simple(legal)
        scored.sort(key=lambda x: x[0], reverse=True)
        best_move = scored[0][1]

        if scramble or mode == "attack":
            return best_move

        # Human stall/release reaction.
        margin = rem_own - rem_opp_partner
        partner_ahead = (rem_partner - rem_opp_partner) >= 600.0
        can_sit = (
            rem_own > 800.0
            and margin > 350.0
            and not partner_danger
            and (partner_adv >= 50 or partner_ahead)
        )
        if not can_sit:
            return best_move
        sit_budget = rng.uniform(150.0, 750.0) * self.stall_scale
        t0 = time.monotonic()
        while not match.is_over():
            time.sleep(0.01)
            if match.is_over():
                return None
            live = match.light_state()
            rem_own_now = live.remaining[seat]
            rem_opp_partner_now = live.remaining[opposing_partner_seat(seat)]
            rem_partner_now = live.remaining[partner_seat(seat)]
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if elapsed_ms >= sit_budget:
                break
            if rem_own_now <= 600.0 or (rem_own_now - rem_opp_partner_now) <= 300.0:
                break
            # Sudden tempo swing can release the stall early.
            if self.brain.get_mode(seat) == "attack":
                break
            partner_adv_now = partner_material_advantage(match, seat)
            if partner_adv_now <= 0 and (rem_partner_now - rem_opp_partner_now) <= 100.0:
                break
            # Release immediately if partner now needs a piece we can capture.
            req = self.brain.get_request(partner_seat(seat))
            if req is not None:
                rescue = self._can_satisfy_request(board, req)
                if rescue is not None and partner_adv_now <= -50:
                    return rescue
        return best_move


def best_single_candidate_move_simple(legal: List[Tuple[Candidate, chess.Move]]) -> chess.Move:
    return max(legal, key=lambda cm: cm[0].cp)[1]


class MCTSLiteAgent(ScriptedSeatAgent):
    """Flat Monte-Carlo (MCTS-lite) bot with heuristic playouts.

    Uses random weighted rollouts on its own board only (no partner
    coordination). Represents an unknown-architecture, non-alpha-beta opponent.
    """

    def __init__(
        self,
        brain: ScriptedBrain,
        seat: int,
        candidates: int = 8,
        rollouts: int = 3,
        depth: int = 3,
        budget_ms: float = 45.0,
    ) -> None:
        super().__init__(brain, seat)
        self.candidates = candidates
        self.rollouts = rollouts
        self.depth = depth
        self.budget_ms = budget_ms

    def _playout_policy(self, board: chess.Board, rng: random.Random) -> chess.Move:
        moves = list(board.generate_legal_moves())
        if len(moves) == 1:
            return moves[0]
        # Weighted random: captures and drops get higher weight.
        weights: List[float] = []
        for m in moves:
            w = 1.0
            if m.drop:
                w += 2.0 + 0.01 * PIECE_VALUES[m.drop]
            elif board.is_capture(m):
                cap_pt = board.piece_type_at(m.to_square)
                if board.is_en_passant(m):
                    cap_pt = chess.PAWN
                w += 6.0 + (PIECE_VALUES.get(cap_pt, 0) / 100.0 if cap_pt else 0.0)
            if m.promotion:
                w += 5.0
            weights.append(w)
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for m, w in zip(moves, weights):
            acc += w
            if r <= acc:
                return m
        return moves[-1]

    def _rollout_value(self, board: chess.Board, our_color: int, rng: random.Random) -> float:
        """Material value difference for us after a heuristic playout."""
        b = board.copy(stack=False)
        for _ in range(self.depth):
            if b.is_game_over():
                break
            try:
                m = self._playout_policy(b, rng)
            except Exception:
                break
            b.push(m)
        # Evaluate placement material only (pockets vary between boards in real
        # bughouse; single-board material is a stable rollout signal).
        us = 0
        them = 0
        for piece in b.piece_map().values():
            if piece.piece_type == chess.KING:
                continue
            if piece.color == our_color:
                us += PIECE_VALUES[piece.piece_type]
            else:
                them += PIECE_VALUES[piece.piece_type]
        return float(us - them)

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if match.is_over():
            return None
        board = match.board_copy(board_of_seat(seat))
        legal = list(board.generate_legal_moves())
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0]
        rng = self.brain.rng_for(seat)
        t0 = time.monotonic()
        # Rank candidate moves quickly, keep a mix of tactical and random moves.
        quick = []
        quick_by_move: Dict[chess.Move, float] = {}
        for m in legal:
            s = _move_heuristic(board, m, rng, 0.0, capture_mult=1.2, check_bonus=30.0, drop_bonus=20.0)
            quick.append((s, m))
            quick_by_move[m] = s
        quick.sort(key=lambda x: x[0], reverse=True)
        top = [m for _, m in quick[: self.candidates]]
        if len(legal) > len(top):
            extra = rng.sample(legal, k=min(2, len(legal) - len(top)))
            for m in extra:
                if m not in top:
                    top.append(m)
        best_val: Optional[float] = None
        best_move = top[0]
        for m in top:
            if match.is_over():
                return None
            if (time.monotonic() - t0) * 1000.0 > self.budget_ms and best_val is not None:
                break
            b_after = board.copy(stack=False)
            b_after.push(m)
            if b_after.is_checkmate():
                return m
            total = 0.0
            for _ in range(self.rollouts):
                total += self._rollout_value(b_after, board.turn, rng)
            val = total / self.rollouts + 0.05 * quick_by_move.get(m, 0.0)
            if best_val is None or val > best_val:
                best_val = val
                best_move = m
        return best_move


# ===========================================================================
# Agent factories
# ===========================================================================
def engine_settings_from_args(engine_path: str, nnue_path: Optional[str], **kwargs: Any) -> EngineSettings:
    return EngineSettings(engine_path=engine_path, nnue_path=nnue_path, **kwargs)
