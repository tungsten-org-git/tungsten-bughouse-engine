"""Two-board team coordinator for the bughouse engine.

Architecture
------------
* One TeamCoordinator owns two Fairy-Stockfish processes (one per partner
  board). Each process is used by its own board worker only, so a board never
  waits on the other board's search or probe IPC.
* Counterfactual partner piece valuation:
    For the current partner-board position B and each piece type p in
    {P, N, B, R, Q} we run cached shallow FSF probes with p injected into our
    partner's pocket and into the opposing partner's pocket:
        delta_partner(p) = V_B(pocket_B + p) - V_B(pocket_B)     (partner view)
        delta_opp(p)     = V_opp(opp_pocket_B + p) - V_opp(opp_pocket_B)
    Probes are cached by the partner-board FEN key (pocket + placement + side
    to move + castling + ep) shared by both workers.
* Candidate moves come from FSF MultiPV on our board. Candidates within a
  tactical window of the best single-board score are scored with:
        total = single_board_cp
                + w_cap  * sum(delta_partner(transfer_type of captured))
                - w_risk * (exposure_after - exposure_before)
    Captured promoted pieces demote to a pawn on transfer. Exposure is a
    smooth attack-based risk model multiplied by delta_opp, so it does not
    assume the opponent follows one exact engine line.
* Clock-aware stalling ("sitting"): the coordinator tracks all four clocks,
  compares our clock with the opposing partner's clock on the other board,
  holds back risky moves or waits for a winning partner, releases immediately
  when the partner needs a piece we can capture, and always leaves a latency
  safety buffer so stalled search never flags.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import chess

from .rules import (
    CAPTURABLE_PIECE_TYPES,
    PIECE_VALUES,
    RISK_VALUES,
    CapturedPiece,
    opposing_partner_seat,
    partner_seat,
    simulate_move_for_exposure,
)
from .uci_engine import (
    Candidate,
    SearchResult,
    UCIEngine,
    candidate_legal_moves,
    score_to_probe_value,
)


# --------------------------------------------------------------------------- config
@dataclass
class EngineSettings:
    engine_path: str = "engine/fairy-stockfish"
    nnue_path: Optional[str] = "engine/bughouse-cd8cceab93fe.nnue"
    threads: int = 1
    hash_mb: int = 16
    probe_nodes: int = 1000
    probe_value_clamp: float = 3000.0
    probe_delta_clamp: float = 1500.0
    nodes_per_ms: float = 6.0
    min_main_nodes: int = 2000
    max_main_nodes: int = 16000
    main_search_hard_timeout_s: float = 0.6
    probe_guard_ms: float = 140.0


@dataclass
class HeroWeights:
    # Counterfactual valuation weights.
    w_cap: float = 1.0
    w_risk: float = 1.0
    multipv: int = 4
    window_cp: float = 150.0
    # Stalling ("sitting") parameters.
    stall_enabled: bool = True
    stall_feed_cp: float = 200.0
    stall_max_ms: float = 1000.0
    stall_min_ms: float = 60.0
    stall_win_cp: float = 200.0
    stall_time_adv_ms: float = 700.0
    stall_time_adv_min_cp: float = -50.0
    need_eval_cp: float = -50.0
    need_capture_cp: float = 150.0
    # Clock safety and margin parameters.
    latency_buffer_ms: float = 300.0
    clock_margin_buffer_ms: float = 120.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "HeroWeights":
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in fields}
        # Cast to the declared field types.
        for name, f in cls.__dataclass_fields__.items():  # type: ignore[attr-defined]
            if name in clean:
                typ = f.type
                if typ is bool or typ == "bool":
                    clean[name] = bool(clean[name])
                elif typ is int or typ == "int":
                    clean[name] = int(round(float(clean[name])))  # type: ignore[arg-type]
                elif typ is float or typ == "float":
                    clean[name] = float(clean[name])  # type: ignore[arg-type]
        return cls(**clean)  # type: ignore[arg-type]

    @classmethod
    def ablation_no_counterfactual(cls) -> "HeroWeights":
        """Same search core and stalling, but counterfactual piece valuation off."""
        w = cls()
        w.w_cap = 0.0
        w.w_risk = 0.0
        return w

    @classmethod
    def ablation_no_stall(cls) -> "HeroWeights":
        """Counterfactual piece valuation on, stalling off."""
        w = cls()
        w.stall_enabled = False
        return w

    @classmethod
    def ablation_plain_fsf(cls) -> "HeroWeights":
        """Plain single-board MultiPV-1 FSF behaviour through the coordinator."""
        w = cls()
        w.w_cap = 0.0
        w.w_risk = 0.0
        w.stall_enabled = False
        w.multipv = 1
        return w


# --------------------------------------------------------------------------- probes
class ProbeCancelled(Exception):
    pass


@dataclass
class PocketDelta:
    base_for_partner: float
    delta_partner: Dict[int, float]
    delta_opp: Dict[int, float]
    key: str


def _probe_value(
    engine: UCIEngine,
    fen: str,
    perspective: int,
    probe_nodes: int,
    clamp_cp: float,
    cancel_check=None,
) -> float:
    """Shallow FSF search score of ``fen`` from ``perspective``'s point of view."""
    if cancel_check is not None and cancel_check():
        raise ProbeCancelled()
    res = engine.search(fen, nodes=probe_nodes, multipv=1, timeout_s=2.0, cancel_check=cancel_check)
    if cancel_check is not None and cancel_check():
        raise ProbeCancelled()
    if not res.candidates:
        res = engine.search(fen, depth=4, multipv=1, timeout_s=2.0, cancel_check=cancel_check)
        if cancel_check is not None and cancel_check():
            raise ProbeCancelled()
    if not res.candidates:
        return 0.0
    stm = chess.WHITE if fen.split()[1] == "w" else chess.BLACK
    cp = res.candidates[0].cp
    cp = score_to_probe_value(cp, clamp_cp)
    return cp if stm == perspective else -cp


def compute_pocket_deltas(
    engine: UCIEngine,
    fen: str,
    partner_color: int,
    settings: EngineSettings,
    cancel_check=None,
) -> PocketDelta:
    from .rules import inject_pocket_piece, normalize_fen_key

    base = _probe_value(
        engine, fen, partner_color, settings.probe_nodes, settings.probe_value_clamp, cancel_check
    )
    delta_partner: Dict[int, float] = {}
    delta_opp: Dict[int, float] = {}
    opp_color = not partner_color
    clamp = settings.probe_delta_clamp
    for pt in CAPTURABLE_PIECE_TYPES:
        if cancel_check is not None and cancel_check():
            raise ProbeCancelled()
        fen_own = inject_pocket_piece(fen, partner_color, pt)
        v_own = _probe_value(
            engine, fen_own, partner_color, settings.probe_nodes, settings.probe_value_clamp, cancel_check
        )
        delta_partner[pt] = max(-clamp, min(clamp, v_own - base))

        fen_opp = inject_pocket_piece(fen, opp_color, pt)
        v_opp_from_partner = _probe_value(
            engine, fen_opp, partner_color, settings.probe_nodes, settings.probe_value_clamp, cancel_check
        )
        # Opponent's gain = -(change in partner-perspective value).
        delta_opp[pt] = max(-clamp, min(clamp, base - v_opp_from_partner))
    return PocketDelta(
        base_for_partner=base,
        delta_partner=delta_partner,
        delta_opp=delta_opp,
        key=normalize_fen_key(fen),
    )


class PocketDeltaCache:
    """Thread-safe cache of partner-board pocket probes keyed by FEN."""

    def __init__(self, max_size: int = 4096) -> None:
        self.max_size = max_size
        self._lock = threading.Lock()
        self._data: "OrderedDict[Tuple[str, int], PocketDelta]" = OrderedDict()
        self._inflight: Dict[Tuple[str, int], threading.Event] = {}
        self.hits = 0
        self.misses = 0

    def get_or_compute(
        self,
        fen: str,
        partner_color: int,
        engine: UCIEngine,
        settings: EngineSettings,
        cancel_check=None,
    ) -> PocketDelta:
        from .rules import normalize_fen_key

        key = (normalize_fen_key(fen), partner_color)
        while True:
            if cancel_check is not None and cancel_check():
                raise ProbeCancelled()
            with self._lock:
                if key in self._data:
                    self._data.move_to_end(key)
                    self.hits += 1
                    return self._data[key]
                ev = self._inflight.get(key)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[key] = ev
                    owner = True
                else:
                    owner = False
            if owner:
                try:
                    result = compute_pocket_deltas(engine, fen, partner_color, settings, cancel_check)
                except BaseException:
                    with self._lock:
                        self._inflight.pop(key, None)
                        ev.set()
                    raise
                with self._lock:
                    self._data[key] = result
                    self._data.move_to_end(key)
                    while len(self._data) > self.max_size:
                        self._data.popitem(last=False)
                    self._inflight.pop(key, None)
                    self.misses += 1
                    ev.set()
                return result
            # Wait for the owner computation, then re-check the cache.
            ev.wait(timeout=3.0)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "size": len(self._data)}


# --------------------------------------------------------------------------- scoring
def exposure_contributions(
    board: chess.Board,
    our_color: int,
    delta_opp_by_pt: Dict[int, float],
) -> Dict[int, Tuple[int, float, float]]:
    """Smooth exposure of our pieces to capture on our board.

    For each of our non-king pieces attacked by the opponent, risk is:
        1.0                                   if undefended
        max(0, (v_piece - v_cheapest_attacker) / v_piece)   if defended
    The contribution is risk * delta_opp(piece type). This is continuous and
    does not assume the opponent plays a specific engine line.
    """
    out: Dict[int, Tuple[int, float, float]] = {}
    opp = not our_color
    for sq, piece in board.piece_map().items():
        if piece.color != our_color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers_mask(opp, sq)
        if not attackers:
            continue
        attacker_types = []
        only_king = True
        for asq in chess.scan_forward(attackers):
            at = board.piece_type_at(asq)
            if at is not None:
                attacker_types.append(at)
                if at != chess.KING:
                    only_king = False
        if not attacker_types:
            continue
        defenders = board.attackers_mask(our_color, sq)
        defender_types = []
        for dsq in chess.scan_forward(defenders):
            dt = board.piece_type_at(dsq)
            if dt is not None:
                defender_types.append(dt)
        vq = RISK_VALUES[piece.piece_type]
        if not defender_types:
            risk = 1.0
        elif only_king:
            # Enemy king can only capture an undefended piece; it is defended.
            risk = 0.0
        else:
            non_king = [t for t in attacker_types if t != chess.KING]
            va = min(RISK_VALUES[t] for t in non_king)
            risk = max(0.0, (vq - va) / vq)
            if risk == 0.0:
                # Cheapest attacker is at least as valuable as our piece; the
                # opponent can still take tactically, keep a small smooth risk.
                risk = 0.03
        if risk <= 0.0:
            continue
        contrib = risk * float(delta_opp_by_pt.get(piece.piece_type, 0.0))
        out[sq] = (piece.piece_type, risk, contrib)
    return out


def total_exposure(contrib: Dict[int, Tuple[int, float, float]]) -> float:
    return sum(v[2] for v in contrib.values())


@dataclass
class ScoredMove:
    candidate: Candidate
    move: chess.Move
    single_cp: float
    cap_gain: float
    exposure_before: float
    exposure_after: float
    exposure_delta_raw: float
    total: float
    captured_transfer: Optional[int] = None
    captured_promoted: bool = False

    @property
    def feed_new(self) -> float:
        return max(0.0, self.exposure_delta_raw)


class TeamShared:
    """Small shared state between the two partner board workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # seat -> (cp, mate, fen, timestamp)
        self._last_eval: Dict[int, Tuple[float, Optional[int], str, float]] = {}

    def update_eval(self, seat: int, cp: float, mate: Optional[int], fen: str) -> None:
        with self._lock:
            self._last_eval[seat] = (cp, mate, fen, time.monotonic())

    def get_eval(self, seat: int) -> Optional[Tuple[float, Optional[int], str, float]]:
        with self._lock:
            return self._last_eval.get(seat)


# --------------------------------------------------------------------------- worker
class HeroBoardWorker:
    def __init__(
        self,
        coordinator: "TeamCoordinator",
        seat: int,
        settings: EngineSettings,
        weights: HeroWeights,
    ) -> None:
        from .rules import board_of_seat, color_of_seat

        self.coord = coordinator
        self.seat = seat
        self.board_idx = board_of_seat(seat)
        self.color = color_of_seat(seat)
        self.partner_seat = partner_seat(seat)
        self.partner_board_idx = board_of_seat(self.partner_seat)
        self.partner_color = color_of_seat(self.partner_seat)
        self.settings = settings
        self.weights = weights
        self.engine = UCIEngine(
            engine_path=settings.engine_path,
            nnue_path=settings.nnue_path,
            variant="bughouse",
            threads=settings.threads,
            hash_mb=settings.hash_mb,
            multi_pv=max(1, int(weights.multipv)),
            name=f"hero-seat{seat}",
        )
        self.move_counter = 0

    def close(self) -> None:
        self.engine.close()

    # -------------------------------------------------------------- search utils
    def _search_candidates(
        self,
        board: chess.Board,
        fen: str,
        nodes: int,
        timeout_s: float,
        cancel_check=None,
    ) -> List[Tuple[Candidate, chess.Move]]:
        from .rules import legal_uci_list, uci_to_legal

        mpv = max(1, int(self.weights.multipv))
        res = self.engine.search(
            fen,
            nodes=nodes,
            multipv=mpv,
            timeout_s=timeout_s,
            cancel_check=cancel_check,
        )
        legal = candidate_legal_moves(board, res.candidates)
        if not legal:
            # FSF bughouse can output a root evasion with a virtual drop (a
            # piece not in our pocket) when in check. Re-search over legal
            # moves only. Also covers sparse MultiPV output on timeout.
            legal_list = legal_uci_list(board)
            if legal_list:
                res = self.engine.search(
                    fen,
                    nodes=max(500, min(nodes, 3000)),
                    multipv=min(mpv, max(1, len(legal_list))),
                    searchmoves=legal_list,
                    timeout_s=timeout_s,
                    cancel_check=cancel_check,
                )
                legal = candidate_legal_moves(board, res.candidates)
        if not legal and res.bestmove:
            m = uci_to_legal(board, res.bestmove)
            if m is not None:
                legal = [
                    (
                        Candidate(move=m.uci(), cp=0.0, mate=None, depth=res.depth, multipv=1, pv=[m.uci()]),
                        m,
                    )
                ]
        return legal

    def _score_candidates(
        self,
        board: chess.Board,
        legal: List[Tuple[Candidate, chess.Move]],
        deltas: PocketDelta,
    ) -> List[ScoredMove]:
        w = self.weights
        best_single = max(c.cp for c, _ in legal)
        window = [cm for cm in legal if cm[0].cp >= best_single - w.window_cp]
        if not window:
            window = legal
        before_contrib = exposure_contributions(board, self.color, deltas.delta_opp)
        before_total = total_exposure(before_contrib)
        scored: List[ScoredMove] = []
        for cand, move in window:
            b_after, cap = simulate_move_for_exposure(board, move)
            after_contrib = exposure_contributions(b_after, self.color, deltas.delta_opp)
            after_total = total_exposure(after_contrib)
            cap_gain = 0.0
            transfer_type = None
            was_promoted = False
            if cap is not None:
                transfer_type = cap.transfer_type  # pawn if captured piece was promoted
                was_promoted = cap.was_promoted
                cap_gain = float(deltas.delta_partner.get(transfer_type, 0.0))
            exp_delta = after_total - before_total
            total = cand.cp + w.w_cap * cap_gain - w.w_risk * exp_delta
            scored.append(
                ScoredMove(
                    candidate=cand,
                    move=move,
                    single_cp=cand.cp,
                    cap_gain=cap_gain,
                    exposure_before=before_total,
                    exposure_after=after_total,
                    exposure_delta_raw=exp_delta,
                    total=total,
                    captured_transfer=transfer_type,
                    captured_promoted=was_promoted,
                )
            )
        return scored

    @staticmethod
    def _best_rescue(scored: List[ScoredMove], need_capture_cp: float) -> Optional[ScoredMove]:
        rescues = [s for s in scored if s.cap_gain >= need_capture_cp]
        if not rescues:
            return None
        return max(rescues, key=lambda s: s.total)

    # -------------------------------------------------------------- main entry
    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        if seat != self.seat:
            raise ValueError(f"worker for seat {self.seat} asked for seat {seat}")
        w = self.weights
        s = self.settings
        snap = match.snapshot()
        if snap.game_over:
            return None
        our_board = snap.boards[self.board_idx]
        our_fen = snap.fens[self.board_idx]
        partner_fen = snap.fens[self.partner_board_idx]
        rem_own = snap.remaining[self.seat]
        avail_ms = max(5.0, rem_own - w.latency_buffer_ms)
        nodes = int(max(s.min_main_nodes, min(s.max_main_nodes, avail_ms * s.nodes_per_ms)))
        if avail_ms < 100.0:
            nodes = max(300, min(nodes, 1200))
        timeout_s = max(0.02, min(avail_ms / 1000.0, s.main_search_hard_timeout_s))
        legal = self._search_candidates(
            our_board, our_fen, nodes, timeout_s, cancel_check=match.is_over
        )
        if match.is_over():
            return None
        if not legal:
            first = next(our_board.generate_legal_moves(), None)
            return first
        # Record our board evaluation for the partner worker / stalling logic.
        best_single_c, _ = max(legal, key=lambda cm: cm[0].cp)
        self.coord.shared.update_eval(self.seat, best_single_c.cp, best_single_c.mate, our_fen)

        self.coord.bump("moves")
        need_deltas = (w.w_cap != 0.0) or (w.w_risk != 0.0) or w.stall_enabled
        if not need_deltas:
            self.coord.bump("no_deltas_path")
            return best_single_candidate_move(legal)

        live = match.light_state()
        rem_now = live.remaining[self.seat]
        if rem_now <= w.latency_buffer_ms + s.probe_guard_ms:
            # Not enough time for probes; play the best legal single-board move.
            self.coord.bump("probe_skips_time")
            return best_single_candidate_move(legal)
        try:
            deltas = self.coord.cache.get_or_compute(
                partner_fen,
                self.partner_color,
                self.engine,
                s,
                cancel_check=match.is_over,
            )
        except ProbeCancelled:
            return None
        if match.is_over():
            return None
        scored = self._score_candidates(our_board, legal, deltas)
        if not scored:
            return best_single_candidate_move(legal)
        best = max(scored, key=lambda x: x.total)

        if not w.stall_enabled:
            return best.move

        if best.single_cp >= 9000.0:
            return best.move
        # Check whether a capture can satisfy our partner's immediate need.
        live = match.light_state()
        if live.game_over:
            return None
        partner_cp, partner_mate = self._partner_eval(live, self.partner_board_idx, deltas)
        partner_danger = (partner_mate is not None and partner_mate < 0) or partner_cp <= w.need_eval_cp
        if partner_danger:
            rescue = self._best_rescue(scored, w.need_capture_cp)
            if rescue is not None:
                self.coord.bump("rescue_release")
                return rescue.move
            # Partner needs help and we cannot capture a needed piece now;
            # do not sit and freeze our board.
            self.coord.bump("partner_danger_release")
            return best.move

        return self._maybe_sit(
            match,
            best,
            scored,
            deltas,
            our_board,
            our_fen,
            partner_fen,
            live,
        )

    def _partner_eval(
        self, live_state, partner_board_idx: int, deltas: PocketDelta
    ) -> Tuple[float, Optional[int]]:
        ev = self.coord.shared.get_eval(self.partner_seat)
        partner_fen_now = live_state.fens[partner_board_idx]
        if ev is not None and ev[2] == partner_fen_now:
            return ev[0], ev[1]
        # Fall back to the shallow partner-board probe value (partner view).
        return deltas.base_for_partner, None

    def _hold_decision(
        self,
        best: ScoredMove,
        deltas: PocketDelta,
        live_state,
        partner_cp: float,
        partner_mate: Optional[int],
        elapsed_ms: float,
        w: HeroWeights,
    ) -> Tuple[bool, str]:
        """Return (should_hold, reason) for the current live state.

        Paired cross-board clocks: our clock vs our partner's opponent's clock
        (seat ^ 2), and our partner's clock vs the same opposing-partner clock.
        """
        rem = live_state.remaining
        rem_own = rem[self.seat]
        rem_partner = rem[self.partner_seat]
        rem_opp_partner = rem[opposing_partner_seat(self.seat)]
        safety = w.latency_buffer_ms
        # Clock margin above the latency safety buffer. Release when it
        # approaches the buffer so a stalled search can never flag.
        if elapsed_ms >= w.stall_max_ms:
            return False, "stall_max"
        if rem_own <= safety + w.clock_margin_buffer_ms:
            return False, "clock_safety"
        if rem_own <= safety + w.stall_min_ms:
            return False, "no_stall_budget"
        if best.single_cp >= 9000.0:
            # We can mate on our own board; do not stall our own attack.
            return False, "own_mate"
        partner_forced_win = partner_mate is not None and partner_mate > 0
        partner_time_adv = (rem_partner - rem_opp_partner) >= w.stall_time_adv_ms
        our_time_adv = (rem_own - rem_opp_partner) >= w.stall_time_adv_ms
        # Paired cross-board clock margin: our clock vs our partner's
        # opponent's clock. Without a lead over the opposing partner (unless
        # the partner has a forced mate) sitting only burns our own clock.
        cross_margin = rem_own - rem_opp_partner
        if cross_margin <= w.clock_margin_buffer_ms and not partner_forced_win:
            return False, "clock_margin"
        # Waiting for the partner is only justified by a forced win or by a
        # cross-board clock advantage combined with a genuinely good partner
        # position, not by a merely even evaluation.
        partner_win = partner_forced_win or (
            (partner_time_adv or our_time_adv) and partner_cp >= w.stall_win_cp
        )
        partner_danger = (partner_mate is not None and partner_mate < 0) or partner_cp <= w.need_eval_cp
        if partner_danger:
            return False, "partner_danger"
        feeds = best.exposure_delta_raw >= w.stall_feed_cp
        if feeds or partner_win:
            return True, ("feed" if feeds else "partner_win")
        return False, "no_hold_reason"

    def _maybe_sit(
        self,
        match,
        best: ScoredMove,
        scored: List[ScoredMove],
        deltas: PocketDelta,
        our_board: chess.Board,
        our_fen: str,
        partner_fen: str,
        live,
    ) -> Optional[chess.Move]:
        w = self.weights
        s = self.settings
        partner_cp, partner_mate = self._partner_eval(live, self.partner_board_idx, deltas)
        hold, reason = self._hold_decision(best, deltas, live, partner_cp, partner_mate, 0.0, w)
        if not hold:
            return best.move
        self.coord.bump("sits")
        self.coord.bump("hold_" + reason)
        sit_start = time.monotonic()
        current_best = best
        current_scored = scored
        current_deltas = deltas
        board_ref = our_board
        our_fen_at = our_fen
        partner_fen_at = partner_fen
        # Adaptive polling interval: short sleeps keep release latency low.
        while True:
            if match.is_over():
                return None
            time.sleep(0.004)
            if match.is_over():
                return None
            live = match.light_state()
            if live.game_over:
                return None
            now = time.monotonic()
            elapsed_ms = (now - sit_start) * 1000.0
            rem = live.remaining
            rem_own = rem[self.seat]
            safety = w.latency_buffer_ms
            # Hard clock safety release: never lose on time due to sitting.
            if rem_own <= safety + 25.0:
                self.coord.bump("release_clock_safety")
                return current_best.move
            partner_cp, partner_mate = self._partner_eval(live, self.partner_board_idx, current_deltas)
            our_changed = live.fens[self.board_idx] != our_fen_at
            partner_changed = live.fens[self.partner_board_idx] != partner_fen_at
            if our_changed or partner_changed:
                refresh_budget = rem_own - safety
                if our_changed:
                    if refresh_budget <= s.probe_guard_ms * 2:
                        return current_best.move
                    board_ref = match.board_copy(self.board_idx)
                    fen_now = live.fens[self.board_idx]
                    avail = refresh_budget
                    nodes = int(
                        max(s.min_main_nodes // 2, min(s.max_main_nodes, avail * s.nodes_per_ms))
                    )
                    timeout_s = max(0.02, min(avail / 1000.0, s.main_search_hard_timeout_s))
                    legal = self._search_candidates(
                        board_ref, fen_now, nodes, timeout_s, cancel_check=match.is_over
                    )
                    if match.is_over():
                        return None
                    if not legal:
                        return current_best.move
                    best_single_c, _ = max(legal, key=lambda cm: cm[0].cp)
                    self.coord.shared.update_eval(
                        self.seat, best_single_c.cp, best_single_c.mate, fen_now
                    )
                    if partner_changed and refresh_budget > s.probe_guard_ms + 140.0:
                        try:
                            current_deltas = self.coord.cache.get_or_compute(
                                live.fens[self.partner_board_idx],
                                self.partner_color,
                                self.engine,
                                s,
                                cancel_check=match.is_over,
                            )
                        except ProbeCancelled:
                            return None
                        if match.is_over():
                            return None
                    rescored = self._score_candidates(board_ref, legal, current_deltas)
                    if rescored:
                        current_scored = rescored
                        current_best = max(current_scored, key=lambda x: x.total)
                    our_fen_at = fen_now
                    partner_fen_at = live.fens[self.partner_board_idx]
                else:
                    # Only partner board changed: refresh deltas and rescore.
                    if refresh_budget <= s.probe_guard_ms + 100.0:
                        return current_best.move
                    try:
                        current_deltas = self.coord.cache.get_or_compute(
                            live.fens[self.partner_board_idx],
                            self.partner_color,
                            self.engine,
                            s,
                            cancel_check=match.is_over,
                        )
                    except ProbeCancelled:
                        return None
                    if match.is_over():
                        return None
                    legal_again = [(x.candidate, x.move) for x in current_scored]
                    rescored = self._score_candidates(board_ref, legal_again, current_deltas)
                    if rescored:
                        current_scored = rescored
                        current_best = max(current_scored, key=lambda x: x.total)
                    partner_fen_at = live.fens[self.partner_board_idx]
                if match.is_over():
                    return None
                live = match.light_state()
                partner_cp, partner_mate = self._partner_eval(
                    live, self.partner_board_idx, current_deltas
                )
                # Immediate release if partner now needs a piece we can capture.
                partner_danger = (partner_mate is not None and partner_mate < 0) or (
                    partner_cp <= w.need_eval_cp
                )
                if partner_danger:
                    rescue = self._best_rescue(current_scored, w.need_capture_cp)
                    if rescue is not None:
                        self.coord.bump("rescue_release")
                        return rescue.move
                    self.coord.bump("release_partner_danger")
                    return current_best.move
            hold, reason = self._hold_decision(
                current_best, current_deltas, live, partner_cp, partner_mate, elapsed_ms, w
            )
            if not hold:
                self.coord.bump("release_" + reason)
                return current_best.move


def best_single_candidate_move(legal: List[Tuple[Candidate, chess.Move]]) -> chess.Move:
    best_c, best_m = max(legal, key=lambda cm: cm[0].cp)
    return best_m


# --------------------------------------------------------------------------- coordinator
class TeamCoordinator:
    """Coordinates the two partner Fairy-Stockfish workers of one team."""

    def __init__(
        self,
        seats: Tuple[int, int],
        weights: Optional[HeroWeights] = None,
        settings: Optional[EngineSettings] = None,
    ) -> None:
        self.seats = tuple(seats)
        if len(self.seats) != 2 or partner_seat(self.seats[0]) != self.seats[1]:
            raise ValueError(f"seats {seats!r} are not partner seats")
        self.weights = weights or HeroWeights()
        self.settings = settings or EngineSettings()
        self.shared = TeamShared()
        self.cache = PocketDeltaCache()
        self._counts_lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self.workers: Dict[int, HeroBoardWorker] = {}
        self._closed = False
        try:
            for seat in self.seats:
                self.workers[seat] = HeroBoardWorker(self, seat, self.settings, self.weights)
        except BaseException:
            for worker in self.workers.values():
                try:
                    worker.close()
                except Exception:
                    pass
            self.workers = {}
            raise

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        worker = self.workers.get(seat)
        if worker is None:
            raise ValueError(f"seat {seat} is not owned by this coordinator ({self.seats})")
        return worker.get_move(match, seat)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for w in self.workers.values():
            try:
                w.close()
            except Exception:
                pass

    def bump(self, key: str, n: int = 1) -> None:
        with self._counts_lock:
            self._counts[key] = self._counts.get(key, 0) + n

    def stats(self) -> Dict[str, object]:
        with self._counts_lock:
            counts = dict(self._counts)
        return {"cache": self.cache.stats(), "decisions": counts}


class CoordinatorSeatAgent:
    """Match seat adapter for a TeamCoordinator board worker."""

    def __init__(self, coordinator: TeamCoordinator, seat: int) -> None:
        self.coordinator = coordinator
        self.seat = seat

    def get_move(self, match, seat: int) -> Optional[chess.Move]:
        return self.coordinator.get_move(match, seat)

    def notify_stop(self) -> None:
        # Hero workers poll match.is_over() themselves; nothing else needed.
        return None

    def close(self) -> None:
        # Coordinator closes both workers together.
        return None
