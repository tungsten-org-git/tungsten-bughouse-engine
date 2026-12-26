"""Bughouse rules layer built on python-chess CrazyhouseBoard.

Board indices and seat indices
------------------------------
There are two boards (0 and 1). Each board has two seats:

    seat = board_index * 2 + color      (color: 0 = White, 1 = Black)

Partner seats are opposite colors on the other board:

    partner_seat = seat ^ 3

A team always has one White seat and one Black seat on different boards.
The two possible team orientations are therefore:

    orientation 0: seats {0, 3}   (White on board 0, Black on board 1)
    orientation 1: seats {1, 2}   (Black on board 0, White on board 1)

Rules implemented here:
* Captures transfer the captured piece to the partner's pocket on the other
  board. A promoted piece is demoted to a pawn when it is transferred.
* Drops must obey normal drop legality (no pawns on rank 1 or 8, drops may
  block check, drops may give check or checkmate).
* Checkmate and stalemate both lose for the side to move (Fairy-Stockfish
  bughouse uses stalemateValue = -VALUE_MATE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import chess
from chess.variant import CrazyhouseBoard

WHITE = chess.WHITE
BLACK = chess.BLACK

# Piece values in centipawns, used by scripted bots and risk heuristics.
PIECE_VALUES: Dict[int, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Values in pawn units used by the smooth exposure risk model.
RISK_VALUES: Dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 20.0,
}

CAPTURABLE_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)

PIECE_LETTERS = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}
LETTER_TO_PIECE = {v: k for k, v in PIECE_LETTERS.items()}


def new_board() -> CrazyhouseBoard:
    """Return a fresh bughouse board (standard start position, empty pockets)."""
    return CrazyhouseBoard()


def partner_seat(seat: int) -> int:
    return seat ^ 3


def teammate_seat(seat: int) -> int:
    return seat ^ 3


def opponent_seat(seat: int) -> int:
    """Direct opponent on the same board."""
    return seat ^ 1


def opposing_partner_seat(seat: int) -> int:
    """The opponent player on the other board (our partner's opponent)."""
    return seat ^ 2


def board_of_seat(seat: int) -> int:
    return seat // 2


def color_of_seat(seat: int) -> int:
    return seat & 1


def seat_of(board_idx: int, color: int) -> int:
    return board_idx * 2 + color


def team_orientation_seats(orientation: int) -> Tuple[int, int]:
    """Return the two seats of a team orientation (0 or 1), board order."""
    if orientation == 0:
        return (0, 3)
    if orientation == 1:
        return (1, 2)
    raise ValueError(f"invalid orientation: {orientation!r}")


@dataclass(frozen=True)
class CapturedPiece:
    square: int
    piece_type: int
    was_promoted: bool
    transfer_type: int


def capture_info(board: chess.Board, move: chess.Move) -> Optional[CapturedPiece]:
    """Return information about the piece captured by ``move`` on ``board``.

    Must be called before the move is pushed.
    """
    if move.drop or not board.is_capture(move):
        return None
    if board.is_en_passant(move):
        # White captures en passant to rank 6 (square index 40..47); the black
        # pawn is one rank below. Black captures to rank 3; the white pawn is
        # one rank above.
        cap_sq = move.to_square - 8 if board.turn == WHITE else move.to_square + 8
        piece_type = chess.PAWN
    else:
        cap_sq = move.to_square
        piece_type = board.piece_type_at(cap_sq)
    if piece_type is None:
        return None
    was_promoted = bool(board.promoted & chess.BB_SQUARES[cap_sq])
    transfer_type = chess.PAWN if was_promoted else piece_type
    return CapturedPiece(
        square=cap_sq,
        piece_type=piece_type,
        was_promoted=was_promoted,
        transfer_type=transfer_type,
    )


def apply_bughouse_move(
    boards: List[CrazyhouseBoard], board_idx: int, move: chess.Move
) -> Dict[str, object]:
    """Apply ``move`` on ``boards[board_idx]`` and transfer captured pieces.

    python-chess CrazyhouseBoard puts captured pieces into the mover's own
    pocket. We move that piece to the partner's pocket on the other board
    instead. Returns a record of the move. Raises ValueError for illegal moves.
    """
    board = boards[board_idx]
    if not board.is_legal(move):
        raise ValueError(f"illegal move {move.uci()} in {board.fen()}")
    mover_color = board.turn
    seat = seat_of(board_idx, mover_color)
    cap = capture_info(board, move)
    board.push(move)
    if cap is not None:
        # Undo python-chess's self-pocket transfer.
        board.pockets[mover_color].remove(cap.transfer_type)
        p_seat = partner_seat(seat)
        p_board = boards[board_of_seat(p_seat)]
        p_color = color_of_seat(p_seat)  # equals opponent color on this board
        p_board.pockets[p_color].add(cap.transfer_type)
    return {
        "board": board_idx,
        "seat": seat,
        "uci": move.uci(),
        "captured_type": cap.piece_type if cap else None,
        "captured_promoted": cap.was_promoted if cap else False,
        "transfer_type": cap.transfer_type if cap else None,
    }


def simulate_move_for_exposure(
    board: CrazyhouseBoard, move: chess.Move
) -> Tuple[CrazyhouseBoard, Optional[CapturedPiece]]:
    """Return a copy of ``board`` after ``move`` with partner transfer applied.

    Only our own board copy is needed for exposure scoring; the captured piece
    is removed from our pocket (it goes to the partner) instead of being kept.
    """
    cap = capture_info(board, move)
    b = board.copy(stack=False)
    b.push(move)
    if cap is not None:
        b.pockets[not b.turn].remove(cap.transfer_type)
    return b, cap


def board_winner(board: chess.Board) -> Optional[Tuple[int, str]]:
    """Return (winner_color, reason) if the board is finished, else None.

    In bughouse both checkmate and stalemate lose for the side to move.
    """
    if any(board.generate_legal_moves()):
        return None
    loser = board.turn
    reason = "checkmate" if board.is_check() else "stalemate"
    return (not loser, reason)


def uci_to_legal(board: chess.Board, uci: str) -> Optional[chess.Move]:
    """Parse ``uci`` and return it only if legal on ``board``."""
    if not uci:
        return None
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    try:
        if board.is_legal(move):
            return move
    except (AssertionError, ValueError):
        return None
    return None


def legal_uci_list(board: chess.Board) -> List[str]:
    return [m.uci() for m in board.generate_legal_moves()]


def holdings_string(board: chess.Board) -> str:
    """Return the FSF/python-chess pocket part without brackets."""
    return str(board.pockets[WHITE]).upper() + str(board.pockets[BLACK])


def fen_for_engine(board: chess.Board) -> str:
    """FEN in Fairy-Stockfish bughouse format.

    python-chess CrazyhouseBoard.fen() already uses the FSF layout:
        <placement with ~ promoted marks>[<white pocket><black pocket>] stm ...
    """
    return board.fen()


def normalize_fen_key(fen: str) -> str:
    """Drop halfmove/fullmove counters so cached probes survive ply changes."""
    parts = fen.split()
    if len(parts) >= 4:
        return " ".join(parts[:4])
    return fen


def inject_pocket_piece(fen: str, color: int, piece_type: int) -> str:
    """Return ``fen`` with one piece of ``color``/``piece_type`` added to its pocket.

    ``fen`` is in FSF bughouse format: <placement>[pocket] stm ...
    """
    parts = fen.split()
    if not parts:
        raise ValueError("empty FEN")
    first = parts[0]
    if "[" not in first or "]" not in first:
        raise ValueError(f"FEN has no pocket field: {fen!r}")
    left, rest = first.split("[", 1)
    pocket, tail = rest.split("]", 1)
    letter = PIECE_LETTERS[piece_type]
    if color == WHITE:
        pocket += letter.upper()
    else:
        pocket += letter.lower()
    parts[0] = f"{left}[{pocket}]{tail}"
    return " ".join(parts)


def fen_side_to_move(fen: str) -> int:
    parts = fen.split()
    return WHITE if len(parts) > 1 and parts[1] == "w" else BLACK


def material_value(board: chess.Board, color: int, include_pocket: bool = True) -> int:
    """Raw material value in centipawns for ``color`` on one board."""
    total = 0
    for sq, piece in board.piece_map().items():
        if piece.color == color:
            total += PIECE_VALUES[piece.piece_type]
    if include_pocket:
        for pt, val in PIECE_VALUES.items():
            if pt == chess.KING:
                continue
            total += board.pockets[color].count(pt) * val
    return total


def attack_pressure_on_king(board: chess.Board, attacker_color: int) -> int:
    """Simple integer score for attacking pressure around the enemy king."""
    enemy = not attacker_color
    king_sq = board.king(enemy)
    if king_sq is None:
        return 0
    score = 0
    zone = chess.BB_KING_ATTACKS[king_sq] | chess.BB_SQUARES[king_sq]
    for sq in chess.SquareSet(zone):
        if board.is_attacked_by(attacker_color, sq):
            score += 1
    if board.is_check():
        score += 6 if board.turn == enemy else 0
    return score


def has_any_legal_move(board: chess.Board) -> bool:
    return any(board.generate_legal_moves())
