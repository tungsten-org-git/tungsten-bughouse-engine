# Bughouse Team Engine System (GPLv3)

An open-source two-board bughouse engine built around **Fairy-Stockfish**
(with the bughouse NNUE `bughouse-cd8cceab93fe.nnue`) as the single-board
search core. All engineering effort is in the coordination layer: cross-board
partner piece valuation, clock-aware stalling ("sitting"), a 4-instance match
harness, pluggable opponents, and a reproducible gauntlet with Elo statistics.

Engine repository: <https://github.com/tungsten-org-git/tungsten-bughouse-engine>
(separate from the web app). Browser app:
<https://github.com/tungsten-org-git/tungsten-bughouse>, live on the suite site
<https://tungsten-suite.tungsten-org.workers.dev/bughouse/> and on GitHub Pages
<https://tungsten-org-git.github.io/tungsten-bughouse/>.

License: **GNU GPL v3** (see `LICENSE`). Dependencies are GPLv3-compatible:

* Fairy-Stockfish (GPLv3), pinned commit `4779441312a5ddfbee5e340ce46a6b95d23cd421`
* `bughouse-cd8cceab93fe.nnue` (Fairy-Stockfish bughouse network)
* python-chess 1.11.2 (GPL-3.0), used as the bughouse rule engine

Zero paid APIs, zero cloud GPU, zero giant neural training. Everything runs on
local CPU with free open-source tools.

## Engine setup

```bash
pip install -r requirements.txt
bash scripts/fetch_engine.sh      # downloads the NNUE, clones + builds FSF
```

`scripts/fetch_engine.sh` installs:

* `engine/bughouse-cd8cceab93fe.nnue`
  (`sha256 cd8cceab93fed185b79932414d1a0823f40e15a09ca9776ceab7c9c5272ddc13`)
* `engine/fairy-stockfish` (FSF `261226` from the pinned commit above)

Note: the older 2021 `Fairy-Stockfish 14 LB` release binary is not used because
it predates the bughouse FEN promoted-piece (`~`) and two-board features of
current upstream. See `engine/ENGINE_INFO.txt`.

## Layout

```
bughouse/
  rules.py        bughouse rules: partner transfer, promoted->pawn demotion,
                  drop legality, stalemate loss, FEN helpers, seat identities
  clocks.py       four-clock model (per-seat clocks, runs only on your turn)
  uci_engine.py   UCI subprocess wrapper (reader thread, cancel, MultiPV parse)
  coordinator.py  TeamCoordinator: two FSF workers, pocket probe cache,
                  counterfactual scoring, smooth exposure risk, stalling
  agents.py       external UCI/CECP adapters + scripted bots + human proxy + MCTS
  teams.py        team builders: swapped colors and swapped board pairings
  match.py        4-instance concurrent match harness (two boards, 4 clocks)
  gauntlet.py     archetype gauntlet, JSONL records, Wilson Elo stats, compare
  spsa.py         SPSA scalar weight tuning on the screening gauntlet
  selftest.py     rule/clock/probe/cache checks
  cli.py          selftest | smoke | gauntlet | tune | report | compare
scripts/fetch_engine.sh
engine/           Fairy-Stockfish binary, NNUE, ENGINE_INFO.txt
results/          raw JSONL logs, per-config summaries, SPSA logs
REPORT.md         exact commands and raw final gauntlet results
```

## Architecture

### Seats and teams

Seats are `seat = board * 2 + color` (0 = White, 1 = Black). The two partner
seats on different boards are `seat ^ 3`:

* Team orientation 0: seats `{0, 3}` (White on board 0, Black on board 1)
* Team orientation 1: seats `{1, 2}` (Black on board 0, White on board 1)

Swapped colors = assigning a team orientation 0 or 1. Swapped board pairings =
which of a team's two engine instances sits on board 0 vs board 1
(`pairing = "straight" | "swapped"`). The gauntlet alternates both.

Captures transfer the captured piece to the partner's pocket on the other board.
A captured promoted piece is demoted to a pawn on transfer (`~` promoted marker
in FSF FEN, python-chess `promoted` bitboard). Pawn drops on ranks 1/8 are
illegal; drops may block check and may give check or checkmate. Checkmate and
stalemate both lose for the side to move (FSF bughouse semantics).

### Team coordinator (`coordinator.py`)

One `TeamCoordinator` owns **two Fairy-Stockfish processes**, one per partner
seat. Each board worker exclusively uses its own FSF process for both its main
MultiPV search and its partner-board probes, so one board never waits for the
other board's IPC or search.

1. **Main candidate search** on our board with FSF (bughouse variant, NNUE):
   `MultiPV 4`, node budget scaled by remaining clock (2000..16000 nodes,
   6 nodes/ms, hard timeout 0.6s), candidates filtered to legal moves via
   python-chess. If FSF emits a virtual-drop evasion when in check (a piece not
   in our pocket), the worker re-searches with `searchmoves` restricted to
   legal moves. `MultiPV 4` was chosen after validation: `MultiPV 8` halved
   effective depth per line and lost to the plain MultiPV-1 ablation.
2. **Counterfactual partner piece valuation** on the partner board `B`:
   for each `p in {P, N, B, R, Q}` run cached shallow FSF probes (`go nodes
   1000`, `MultiPV 1`) with `p` injected into our partner's pocket and into the
   opposing partner's pocket:

   ```
   delta_partner(p) = V_B(pocket_B + p) - V_B(pocket_B)           # partner view
   delta_opp(p)     = V_opp(opp_pocket_B + p) - V_opp(opp_pocket_B)
   ```

   All probes for a partner-board FEN are cached by the normalized FEN key
   (placement+pockets+stm+castling+ep) in a shared `PocketDeltaCache`
   (`probe_nodes = 1000`; values clamped to +/-3000 cp, deltas to +/-1500 cp).
   In the gauntlet logs the cache hit/miss counters are in `hero_stats`.
3. **Candidate scoring** within the tactical window (`single_cp >= best -
   window_cp`, default 150 cp; default `w_cap = w_risk = 1.0`):

   ```
   total = single_board_cp
           + w_cap  * delta_partner(transfer_type of captured piece)
           - w_risk * (exposure_after - exposure_before)
   ```

   * `transfer_type` handles promoted-piece demotion to pawn on capture.
   * Exposure is a smooth risk model on our board after the candidate move: for
     each of our attacked non-king pieces, `risk = 1.0` if undefended, else
     `max(0, (v_piece - v_cheapest_attacker) / v_piece)` (with a small 0.03
     floor when the attacker is not cheaper). Contribution = `risk *
     delta_opp(piece_type)`. The delta before/after the move is subtracted, so
     moving a piece to safety earns a bonus and hanging a piece to recapture is
     penalized. This is continuous and does not assume the opponent follows a
     specific engine line.
4. **Clock-aware stalling ("sitting")**:
   * all four clocks are tracked continuously by `match.MatchClock`;
   * paired cross-board clocks: our clock vs our partner's opponent's clock
     (`seat ^ 2`), and our partner's clock vs the same opposing-partner clock;
   * hold back a move when moving exposes a high-`delta_opp` piece
     (`exposure_delta >= stall_feed_cp`) or when our partner has a forced win
     (mate score) or a cross-board time advantage (`stall_time_adv_ms`) with a
     good partner position (`partner_cp >= stall_win_cp`);
   * the paired clock margin `our_clock - opposing_partner_clock` must exceed
     `clock_margin_buffer_ms` (unless the partner has a forced mate); without
     that lead, sitting only burns our own clock and probes, so the coordinator
     plays immediately (release reason `clock_margin`). This was added after an
     early version sat until the safety buffer against fast opponents, drained
     the clock and skipped 20% of counterfactual probes;
   * release immediately when our partner is in danger and the chosen move can
     capture a piece with `delta_partner >= need_capture_cp` (rescue release),
     when the partner is in danger and no rescue exists, when no hold reason
     remains, after `stall_max_ms`, or when remaining clock approaches the
     latency safety buffer (`latency_buffer_ms + clock_margin_buffer_ms`);
   * during a sit, if the partner board or our pockets change, the worker
     refreshes deltas/candidates when the clock allows it; if the own clock is
     too low for refresh it releases the already-computed move immediately.
     A hard release at `remaining <= latency_buffer_ms + 25 ms` guarantees that
     a stalled search never flags.
   * own mate (single-board mate score) is always played immediately.

### Match harness (`match.py`)

A `Match` runs two board threads and a clock monitor thread:

* 4 seats, each with an agent implementing `get_move(match, seat)`;
* both boards move concurrently; moves on one board transfer captured pieces
  into the other board's pockets under one lock;
* real monotonic clocks per seat, increments after each move, flag detection by
  the monitor (and when a move arrives after the flag);
* illegal move / illegal agent return / agent exception ends the game as a loss
  with reason and counts for the stats;
* clean teardown: stop searches and sitting loops, join threads, quit/terminate
  all engine subprocesses (`quit`, then `terminate`, then `kill` fallback).

### Opponents (`agents.py`, `teams.py`, `gauntlet.py`)

* **External UCI** (`ExternalUCIAgent`): launches any UCI engine, sets
  `UCI_Variant bughouse` and `EvalFile`, supports fixed nodes, movetime, and
  standard UCI clock mode (`go wtime btime winc binc`), validates moves and
  falls back to a `searchmoves` legal-move search if the engine returns a
  virtual-drop evasion.
* **External CECP/XBoard** (`ExternalCECPAgent`): speaks `xboard`, `protover 2`,
  `variant bughouse`, `setboard` with pocket FEN, `time`/`otim` in centiseconds,
  `go`, parses `move`, answers `ping`, and optionally relays `tellics ptell`
  partner messages between the two partner engines (`CECPTeamLink`). It sends
  `ptell fast` and a bounded `ptell go` to itself so FSF's XBoard partner-sit
  logic cannot burn the whole clock. `--include-cecp` adds a cooperative
  external FSF CECP pair to the gauntlet.
* **Hivemind / other local bot**: pass `--hivemind-cmd /path/to/bot` or
  `--external-uci-cmd /path/to/bot` to add a plugged external UCI profile to the
  `diverse` archetype. Nothing is faked when the binary is absent.
* **Scripted in-process bots**: `NoisyPolicyAgent`, `MaterialDumperAgent`,
  `PatientStallerAgent`, `HumanProxyAgent` (FSF MultiPV core + aggressive
  piece requests, sharp sacrifices, tempo swings, time scrambles, stall/release
  reactions) and `MCTSLiteAgent` (flat Monte-Carlo heuristic rollouts).

## Reproducing

```bash
# 1. Rules, clock, probe and cache self-test
python3 -m bughouse.cli selftest

# 2. Smoke games across all opponent kinds
python3 -m bughouse.cli smoke --games 1

# 3. Full gauntlet: 100 games per archetype, default weights
python3 -m bughouse.cli gauntlet --config full --preset default \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_full.jsonl --summary results/final_full_summary.json

# Ablations (same search core, one heuristic disabled)
python3 -m bughouse.cli gauntlet --config abl_nocf --preset abl_nocf \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_abl_nocf.jsonl --summary results/final_abl_nocf_summary.json
python3 -m bughouse.cli gauntlet --config abl_nostall --preset abl_nostall \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_abl_nostall.jsonl --summary results/final_abl_nostall_summary.json

# 4. SPSA weight tuning on a screening gauntlet (logs every evaluation)
python3 -m bughouse.cli tune --iterations 2 --games 6 --seed 20261226 \
  --workers 2 --initial-ms 3000 --inc-ms 80 --out results/spsa_run2.jsonl

# 5. Merge/summarize JSONL logs (optionally Markdown)
python3 -m bughouse.cli report --jsonl results/final_*.jsonl \
  --out-json results/final_combined_summary.json --md results/final_report_table.md

# 6. Per-archetype regression check candidate vs baseline
python3 -m bughouse.cli compare --baseline results/final_abl_nocf.jsonl \
  --candidate results/final_full.jsonl --out-json results/compare_nocf.json
```

### Final results (100 games per archetype, seed 20261226)

The full configuration (counterfactual + sitting) scored human proxy 96-4
(Elo +532.5), FSF baseline 53-47 (Elo +20.7) and diverse 98-2 (Elo +638.2),
for weighted Elo **+410.7 +/- 191.2** and robust objective **+215.7**. Hero lost
zero games on time and played zero illegal moves in 900 games. The
counterfactual valuation improved all three classes over its ablation
(weighted +75.6, no class regression). Sitting improved weighted Elo by 133.0
and two classes, with a -6.9 Elo change against FSF baseline inside the error
bar, so this README makes no claim that sitting improves every class. SPSA
selected weights were rejected on a fresh-seed validation because they lost
one game against both human proxy and diverse. Full commands, raw per-class
numbers, SPSA logs and limits are in [`REPORT.md`](REPORT.md).

### Gauntlet design and statistics

Archetype weights for the weighted Elo:
`human_proxy 0.40`, `fsf_baseline 0.30`, `diverse 0.30`.

Profiles rotate across games within each archetype:

* **human_proxy**: `human_sharp` (high capture bias, frequent tempo swings,
  short stalls), `human_tempo` (patient stalling, lower noise).
* **fsf_baseline**: `fsf_mpv1_nodes` (MultiPV 1, 2500 nodes),
  `fsf_mpv3_nodes` (MultiPV 3, 2400 nodes, hash 32), `fsf_clock_std`
  (standard UCI time management, MultiPV 1, `Move Overhead 15`,
  `Slow Mover 60`). This FSF version has no `Contempt` UCI option, so the
  baseline varies MultiPV, node budget, hash and time-management settings.
* **diverse**: `noisy_medium`, `noisy_chaos`, `dumper_bot`, `staller_bot`,
  `mcts_lite`, `external_uci_classical` (external UCI process with
  `Use NNUE false` classical eval, MultiPV 2), plus optional
  `external_plugged_uci` / `hivemind_external` / `external_cecp_fsf`.

Every game alternates hero orientation (0/1) and both teams' pairings
(straight/swapped) by game index; each profile is rotated by game index, so
each archetype covers multiple distinct opponents.

Metrics per archetype (and per config) from `gauntlet.py`:

* win/loss/draw and score rate;
* Elo relative to an even (0.5) score anchor, with a 95% Wilson score
  interval on the mean game score transformed to the Elo scale (draw = 0.5,
  win = 1, loss = 0; conservative for draws, well defined at 0% and 100%).
  The point estimate is smoothed as `(sum_scores + 0.5) / (n + 1)` and the
  interval ends are clamped to the same smoothing so they stay finite;
* weighted Elo = archetype-weight mean of per-archetype Elo; its error bar is
  the weighted quadrature of per-archetype CI half-widths;
* worst-case Elo = minimum per-archetype Elo;
* robust objective = `0.5 * weighted_Elo + 0.5 * worst_case_Elo` (used by
  SPSA; weight selection favours worst-case robustness);
* average remaining clock at game end for hero and opponent;
* timeout, illegal-move, agent-error counts per team (and opponent engine
  fallback counts);
* average wall time, average total plies, reason counts, and full move lists.

Raw per-game records are written as JSONL; summaries as JSON. SPSA logs every
evaluation (weights, per-archetype results, compact per-game outcomes) to
`results/spsa_*.jsonl` and selected weights to `*_selected_weights.json`.

## Scope and honest limits

* All matches use a small local time control (`3000 ms + 80 ms` in the
  gauntlet) because the whole project must run on 2 local CPU cores with no
  budget. Results at longer time controls may differ.
* Counterfactual probes are shallow FSF node-limited searches (1000 nodes);
  probe deltas are intentionally clamped.
* Baseline FSF with the bughouse NNUE is a strong standalone opponent that
  already values its own pocket via NNUE; the coordinator adds cross-board
  partner information on top.
* Claims about heuristic gains are only made from the full gauntlet results;
  see `REPORT.md` for the recorded command lines and raw outcomes, including
  any class regression and reversion.
