"""Self-tests for rule edge cases, engine probing and clocks."""

from __future__ import annotations

import time
from typing import List

import chess
from chess.variant import CrazyhouseBoard

from .clocks import MatchClock
from .coordinator import (
    EngineSettings,
    HeroWeights,
    PocketDeltaCache,
    exposure_contributions,
)
from .rules import (
    apply_bughouse_move,
    board_winner,
    capture_info,
    fen_for_engine,
    inject_pocket_piece,
    new_board,
    normalize_fen_key,
)
from .uci_engine import UCIEngine, candidate_legal_moves


def run_selftest(engine_path: str = "engine/fairy-stockfish", nnue_path: str = "engine/bughouse-cd8cceab93fe.nnue") -> None:
    checks = 0

    # 1. Promotion demotion on transfer -------------------------------------
    boards = [new_board(), new_board()]
    # Black promoted knight on e5, white pawn d4 captures it. Board 0 white.
    boards[0] = CrazyhouseBoard("4k3/8/8/4n~3/3P4/8/8/4K3[] w - - 0 1")
    boards[1] = new_board()
    move = chess.Move.from_uci("d4e5")
    cap = capture_info(boards[0], move)
    assert cap is not None and cap.was_promoted and cap.transfer_type == chess.PAWN, cap
    rec = apply_bughouse_move(boards, 0, move)
    assert rec["transfer_type"] == chess.PAWN
    # Captured black piece goes to White's partner = Black on board 1.
    assert boards[1].pockets[chess.BLACK].count(chess.PAWN) == 1
    assert boards[1].pockets[chess.BLACK].count(chess.KNIGHT) == 0
    assert boards[0].pockets[chess.WHITE].count(chess.PAWN) == 0
    checks += 1

    # 1b. Non-promoted capture transfers the actual piece type --------------
    boards = [new_board(), new_board()]
    boards[0] = CrazyhouseBoard("4k3/8/8/4n3/3P4/8/8/4K3[] w - - 0 1")
    rec = apply_bughouse_move(boards, 0, chess.Move.from_uci("d4e5"))
    assert rec["transfer_type"] == chess.KNIGHT
    assert boards[1].pockets[chess.BLACK].count(chess.KNIGHT) == 1
    checks += 1

    # 1c. En passant capture transfers a pawn ------------------------------
    boards = [new_board(), new_board()]
    boards[0] = CrazyhouseBoard("4k3/8/8/3pP3/8/8/8/4K3[] w - d6 0 1")
    cap = capture_info(boards[0], chess.Move.from_uci("e5d6"))
    assert cap is not None and cap.piece_type == chess.PAWN and cap.transfer_type == chess.PAWN
    apply_bughouse_move(boards, 0, chess.Move.from_uci("e5d6"))
    assert boards[1].pockets[chess.BLACK].count(chess.PAWN) == 1
    checks += 1

    # 1d. Capture from board 1 transfers to White on board 0 ----------------
    boards = [new_board(), new_board()]
    boards[1] = CrazyhouseBoard("4k3/8/8/8/3rP3/8/8/4K3[] b - - 0 1")
    rec = apply_bughouse_move(boards, 1, chess.Move.from_uci("d4e4"))
    assert rec["transfer_type"] == chess.PAWN
    assert boards[0].pockets[chess.WHITE].count(chess.PAWN) == 1
    checks += 1

    # 2. Drop legality: no pawns on rank 1/8; drop mate legal ---------------
    b = CrazyhouseBoard("4k3/8/8/8/8/8/8/4K3[P] w - - 0 1")
    drops = [m for m in b.generate_legal_moves() if m.drop]
    assert drops and all(chess.square_rank(m.to_square) not in (0, 7) for m in drops)
    b2 = CrazyhouseBoard("6k1/5ppp/8/8/8/8/8/4K3[Q] w - - 0 1")
    q_mate = None
    for m in b2.generate_legal_moves():
        if m.drop == chess.QUEEN:
            b2.push(m)
            mate = b2.is_checkmate()
            b2.pop()
            if mate:
                q_mate = m
                break
    assert q_mate is not None, "drop mate should be legal"
    checks += 1

    # 3. Stalemate is a loss for the side to move (bughouse rule) -----------
    b = CrazyhouseBoard("k7/2K5/1P6/8/8/8/8/8[] b - - 0 1")
    res = board_winner(b)
    assert res == (chess.WHITE, "stalemate"), res
    b = CrazyhouseBoard("k7/1Q6/2K5/8/8/8/8/8[] b - - 0 1")
    res2 = board_winner(b)
    assert res2 == (chess.WHITE, "checkmate"), res2
    checks += 1

    # 4. FEN pocket injection and promoted marker round-trip ----------------
    b = CrazyhouseBoard("4k3/8/8/8/8/5N~2/8/4K3[Qp] w - - 0 1")
    fen = fen_for_engine(b)
    assert "N~" in fen and "[Qp]" in fen, fen
    f2 = inject_pocket_piece(fen, chess.WHITE, chess.KNIGHT)
    b_parsed = CrazyhouseBoard(f2)
    assert b_parsed.pockets[chess.WHITE].count(chess.KNIGHT) == 1
    assert b_parsed.pockets[chess.BLACK].count(chess.PAWN) == 1
    assert normalize_fen_key(f2).endswith("w - - 0") or "w" in normalize_fen_key(f2).split()
    checks += 1

    # 5. Clock model --------------------------------------------------------
    clk = MatchClock(1000, 50)
    clk.start(active_seats=[0, 2], now=100.0)
    assert abs(clk.remaining_ms(0, now=100.5) - 500.0) < 1e-6
    rem = clk.finish_turn(0, 0, now=100.4)
    assert abs(rem - 600.0) < 1e-6  # 1000 - 400
    assert abs(clk.remaining[0] - 650.0) < 1e-6  # +50 increment
    clk.set_active(0, 1, now=100.4)
    assert abs(clk.remaining_ms(1, now=100.4) - 1000.0) < 1e-6  # opponent clock untouched
    assert abs(clk.remaining_ms(1, now=100.9) - 500.0) < 1e-6  # opponent clock now running
    checks += 1

    # 6. Engine + pocket probe cache ----------------------------------------
    settings = EngineSettings(engine_path=engine_path, nnue_path=nnue_path, probe_nodes=1200)
    eng = UCIEngine(engine_path, nnue_path, variant="bughouse", multi_pv=3, name="selftest")
    try:
        start_fen = new_board().fen()
        res = eng.search(start_fen, nodes=1200, multipv=3, timeout_s=3.0)
        legal = candidate_legal_moves(new_board(), res.candidates)
        assert len(legal) >= 1 and res.bestmove is not None, (res.bestmove, res.candidates)
        # Check with an illegal pocket: FSF may output virtual drop evasions,
        # ensure our legality filter removes them.
        bcheck = CrazyhouseBoard("4k3/8/8/8/8/8/4r3/4K3[] w - - 0 1")
        res2 = eng.search(bcheck.fen(), nodes=1000, multipv=5, timeout_s=3.0)
        legal2 = candidate_legal_moves(bcheck, res2.candidates)
        assert all(bcheck.is_legal(m) for _c, m in legal2)
    finally:
        eng.close()
    cache = PocketDeltaCache()
    dummy = UCIEngine(engine_path, nnue_path, variant="bughouse", name="probe")
    try:
        pf = CrazyhouseBoard("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1").fen()
        d1 = cache.get_or_compute(pf, chess.BLACK, dummy, settings)
        d2 = cache.get_or_compute(pf, chess.BLACK, dummy, settings)
        assert d1 is d2
        stats = cache.stats()
        assert stats["hits"] >= 1 and stats["misses"] == 1, stats
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            assert d1.delta_partner[pt] > 0, (pt, d1.delta_partner)
            assert d1.delta_opp[pt] > 0, (pt, d1.delta_opp)
        assert d1.delta_partner[chess.QUEEN] > d1.delta_partner[chess.PAWN]
    finally:
        dummy.close()
    checks += 1

    # 7. Exposure risk model sanity -----------------------------------------
    # Knight f3 is attacked by the queen on e3 and is undefended -> risk 1.0.
    b = CrazyhouseBoard("4k3/8/8/8/8/4qN2/8/4K3[] w - - 0 1")
    contrib = exposure_contributions(b, chess.WHITE, {chess.KNIGHT: 500.0})
    # Knight f3 is attacked by queen e3; undefended -> full risk.
    assert contrib and abs(list(contrib.values())[0][1] - 1.0) < 1e-6
    checks += 1

    print(f"SELFTEST OK ({checks} checks)")
