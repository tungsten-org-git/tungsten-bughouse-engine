"""UCI process wrapper for Fairy-Stockfish (non-blocking reader thread).

One UCIEngine instance owns one engine subprocess and must only be used by one
thread at a time. A background reader thread feeds stdout lines into a queue so
that searches can be cancelled with a timeout or a cancel callback.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import chess

MATE_CP_BASE = 10000.0


@dataclass
class Candidate:
    move: str
    cp: float
    mate: Optional[int]
    depth: int
    multipv: int
    pv: List[str] = field(default_factory=list)
    bound: Optional[str] = None


@dataclass
class SearchResult:
    bestmove: Optional[str]
    candidates: List[Candidate]
    depth: int = 0
    nodes: int = 0
    elapsed_ms: float = 0.0
    timed_out: bool = False
    aborted: bool = False
    raw_lines: int = 0


class UCIEngine:
    def __init__(
        self,
        engine_path: str,
        nnue_path: Optional[str] = None,
        variant: str = "bughouse",
        threads: int = 1,
        hash_mb: int = 16,
        multi_pv: int = 1,
        extra_options: Optional[Dict[str, object]] = None,
        startup_timeout: float = 40.0,
        name: str = "engine",
    ) -> None:
        self.engine_path = os.path.abspath(engine_path)
        self.nnue_path = os.path.abspath(nnue_path) if nnue_path else None
        self.variant = variant
        self.name = name
        self.default_threads = threads
        self.default_hash_mb = hash_mb
        self.current_multipv = int(multi_pv)
        self.extra_options = dict(extra_options or {})
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._write_lock = threading.Lock()
        self._closed = False
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._start(startup_timeout)

    # ------------------------------------------------------------------ start
    def _start(self, startup_timeout: float) -> None:
        if not os.path.exists(self.engine_path):
            raise FileNotFoundError(f"engine binary not found: {self.engine_path}")
        self._proc = subprocess.Popen(
            [self.engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            close_fds=True,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.send("uci")
        self._wait_until(lambda line: line.strip() == "uciok", startup_timeout, "uciok")
        self.set_option("UCI_Variant", self.variant)
        if self.nnue_path:
            self.set_option("EvalFile", self.nnue_path)
        self.set_option("Threads", self.default_threads)
        self.set_option("Hash", self.default_hash_mb)
        self.set_option("MultiPV", self.current_multipv)
        self.set_option("Ponder", False)
        self.set_option("UCI_ShowWDL", False)
        for key, val in self.extra_options.items():
            self.set_option(key, val)
        self.sync(timeout=startup_timeout)

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            for line in proc.stdout:
                self._queue.put(line.rstrip("\r\n"))
        except (ValueError, OSError):
            pass
        finally:
            self._queue.put(None)

    # ------------------------------------------------------------------ basic I/O
    def send(self, cmd: str) -> None:
        with self._write_lock:
            if self._closed or self._proc is None or self._proc.stdin is None:
                return
            try:
                self._proc.stdin.write(cmd + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    def _wait_until(
        self,
        predicate: Callable[[str], bool],
        timeout: float,
        what: str,
    ) -> List[str]:
        deadline = time.monotonic() + timeout
        lines: List[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.name}: timeout waiting for {what}")
            try:
                line = self._queue.get(timeout=min(0.05, remaining))
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(
                        f"{self.name}: engine exited with code {self._proc.returncode} while waiting for {what}"
                    )
                continue
            if line is None:
                raise RuntimeError(f"{self.name}: engine closed output while waiting for {what}")
            lines.append(line)
            if predicate(line):
                return lines

    def set_option(self, name: str, value: object) -> None:
        if isinstance(value, bool):
            value = "true" if value else "false"
        self.send(f"setoption name {name} value {value}")

    def sync(self, timeout: float = 10.0) -> None:
        self.send("isready")
        self._wait_until(lambda line: line.strip() == "readyok", timeout, "readyok")

    def set_multipv(self, n: int) -> None:
        n = int(n)
        if n == self.current_multipv:
            return
        self.current_multipv = n
        self.set_option("MultiPV", n)
        self.sync()

    def ucinewgame(self) -> None:
        self.send("ucinewgame")
        self.sync()

    # ------------------------------------------------------------------ search
    def search(
        self,
        fen: str,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
        movetime_ms: Optional[int] = None,
        multipv: int = 1,
        searchmoves: Optional[Iterable[str]] = None,
        timeout_s: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        go_tokens: Optional[List[str]] = None,
        extra_lines: Optional[Iterable[str]] = None,
    ) -> SearchResult:
        """Run a search. Returns parsed MultiPV candidates and bestmove.

        If the search exceeds timeout_s or cancel_check() becomes true, 'stop'
        is sent and the result is flagged aborted/timed_out. Partial candidates
        are returned if the engine sent any before stopping.
        """
        t0 = time.monotonic()
        self.set_multipv(multipv)
        self.send(f"position fen {fen}")
        if extra_lines:
            for line in extra_lines:
                self.send(line)
        go = "go"
        if go_tokens is not None:
            go = "go " + " ".join(go_tokens)
        else:
            if depth is not None:
                go += f" depth {int(depth)}"
            if nodes is not None:
                go += f" nodes {int(nodes)}"
            if movetime_ms is not None:
                go += f" movetime {int(movetime_ms)}"
            if searchmoves is not None:
                moves = list(searchmoves)
                if moves:
                    go += " searchmoves " + " ".join(moves)
        self.send(go)

        per_line: Dict[int, Candidate] = {}
        bestmove: Optional[str] = None
        max_depth = 0
        nodes_seen = 0
        timed_out = False
        aborted = False
        raw_lines = 0
        stop_sent = False
        deadline = None if timeout_s is None else t0 + timeout_s
        last_bestmove_time: Optional[float] = None

        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                timed_out = True
                if not stop_sent:
                    self.send("stop")
                    stop_sent = True
                deadline = time.monotonic() + 1.0
            if cancel_check is not None and not stop_sent and cancel_check():
                aborted = True
                self.send("stop")
                stop_sent = True
                deadline = time.monotonic() + 1.0
            try:
                line = self._queue.get(timeout=0.01)
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(f"{self.name}: engine exited during search")
                continue
            if line is None:
                raise RuntimeError(f"{self.name}: engine closed output during search")
            raw_lines += 1
            s = line.strip()
            if s.startswith("bestmove"):
                parts = s.split()
                bestmove = parts[1] if len(parts) > 1 else None
                if bestmove in ("(none)", "0000"):
                    bestmove = None
                last_bestmove_time = time.monotonic()
                break
            if s.startswith("info ") and " score " in s:
                cand = self._parse_info_line(s)
                if cand is not None:
                    prev = per_line.get(cand.multipv)
                    # Keep the most recent line per multipv. Prefer exact over
                    # bound at the same depth.
                    if prev is None or cand.depth >= prev.depth or (
                        cand.depth == prev.depth and prev.bound and not cand.bound
                    ):
                        per_line[cand.multipv] = cand
                    max_depth = max(max_depth, cand.depth)
            if " nodes " in s and s.startswith("info "):
                toks = s.split()
                for idx, tok in enumerate(toks):
                    if tok == "nodes" and idx + 1 < len(toks):
                        try:
                            nodes_seen = max(nodes_seen, int(toks[idx + 1]))
                        except ValueError:
                            pass
        cands = [per_line[k] for k in sorted(per_line)]
        elapsed = (time.monotonic() - t0) * 1000.0
        return SearchResult(
            bestmove=bestmove,
            candidates=cands,
            depth=max_depth,
            nodes=nodes_seen,
            elapsed_ms=elapsed,
            timed_out=timed_out,
            aborted=aborted,
            raw_lines=raw_lines,
        )

    @staticmethod
    def _parse_info_line(s: str) -> Optional[Candidate]:
        toks = s.split()
        if len(toks) < 4 or toks[0] != "info":
            return None
        depth = 0
        multipv = 1
        cp = 0.0
        mate: Optional[int] = None
        bound: Optional[str] = None
        pv: List[str] = []
        i = 1
        while i < len(toks):
            t = toks[i]
            if t == "depth" and i + 1 < len(toks):
                try:
                    depth = int(toks[i + 1])
                except ValueError:
                    pass
                i += 2
            elif t == "multipv" and i + 1 < len(toks):
                try:
                    multipv = int(toks[i + 1])
                except ValueError:
                    pass
                i += 2
            elif t == "score" and i + 2 < len(toks):
                kind = toks[i + 1]
                try:
                    val = int(toks[i + 2])
                except ValueError:
                    i += 3
                    continue
                if kind == "cp":
                    cp = float(val)
                    mate = None
                elif kind == "mate":
                    mate = val
                    if val > 0:
                        cp = MATE_CP_BASE - val * 100.0
                    elif val < 0:
                        cp = -MATE_CP_BASE - val * 100.0
                    else:
                        cp = 0.0
                i += 3
            elif t in ("upperbound", "lowerbound"):
                bound = t
                i += 1
            elif t == "pv":
                pv = toks[i + 1 :]
                break
            else:
                i += 1
        if "pv" not in toks and bound is None and mate is None and cp == 0.0 and depth == 0:
            return None
        if not pv:
            return None
        return Candidate(
            move=pv[0],
            cp=cp,
            mate=mate,
            depth=depth,
            multipv=multipv,
            pv=pv,
            bound=bound,
        )

    # ------------------------------------------------------------------ teardown
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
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
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            pass
            finally:
                if proc.stdin:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if proc.stdout:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
        if self._reader is not None:
            self._reader.join(timeout=1.0)


def score_to_probe_value(cp: float, clamp_cp: float = 3000.0) -> float:
    return max(-clamp_cp, min(clamp_cp, cp))


def candidate_legal_moves(board: chess.Board, candidates: List[Candidate]) -> List[Tuple[Candidate, chess.Move]]:
    """Filter candidates to legal moves on ``board`` (python-chess validated)."""
    from .rules import uci_to_legal

    out: List[Tuple[Candidate, chess.Move]] = []
    seen = set()
    for c in candidates:
        if c.move in seen:
            continue
        m = uci_to_legal(board, c.move)
        if m is not None:
            out.append((c, m))
            seen.add(c.move)
    return out
