# Bughouse engine: reproducible gauntlet report

Date: 2026-12-26. Budget: **$0**, local CPU only. Engine repo:
<https://github.com/tungsten-org-git/tungsten-bughouse-engine> (GPLv3).
Browser app repo: <https://github.com/tungsten-org-git/tungsten-bughouse> (MIT,
GitHub Pages: <https://tungsten-org-git.github.io/tungsten-bughouse/>).

## What is here

A two-board bughouse team coordinator around the pinned Fairy-Stockfish
bughouse NNUE search core. It adds cross-board partner-pocket valuation,
smooth exposure risk, clock-aware sitting and a 4-instance match harness with a
weighted mixed-opponent gauntlet. This report covers the final gauntlet, the
ablations, SPSA tuning and the validation/reversion decision.

Environment: Linux x86-64, 2 vCPU, 4 GB RAM, Python 3.12, GCC 13.3.
Fairy-Stockfish `261226` from pinned commit
`4779441312a5ddfbee5e340ce46a6b95d23cd421`, NNUE
`bughouse-cd8cceab93fe.nnue`.
Engine sha256 `56a5e59ba86c4e9b8400f5741437f0ab0f0eeb44f04faa6a8730b596d29f9e5e`;
NNUE sha256 `cd8cceab93fed185b79932414d1a0823f40e15a09ca9776ceab7c9c5272ddc13`.

## Commands

```bash
bash scripts/fetch_engine.sh          # downloads NNUE and builds pinned FSF
python3 -m bughouse.cli selftest      # SELFTEST OK (10 checks)
python3 -m bughouse.cli smoke --games 1 --preset default \
  --initial-ms 3000 --inc-ms 80       # 11 games, bad=0

# Final 100 games per archetype (seed 20261226, 3000 ms + 80 ms, 2 workers)
python3 -m bughouse.cli gauntlet --config full --preset default \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_full.jsonl --summary results/final_full_summary.json --quiet
python3 -m bughouse.cli gauntlet --config abl_nocf --preset abl_nocf \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_abl_nocf.jsonl --summary results/final_abl_nocf_summary.json --quiet
python3 -m bughouse.cli gauntlet --config abl_nostall --preset abl_nostall \
  --games 100 --seed 20261226 --workers 2 --initial-ms 3000 --inc-ms 80 \
  --out results/final_abl_nostall.jsonl --summary results/final_abl_nostall_summary.json --quiet

# Merge and regression checks
python3 -m bughouse.cli report --jsonl results/final_full.jsonl \
  results/final_abl_nocf.jsonl results/final_abl_nostall.jsonl \
  --out-json results/final_combined_summary.json --md results/final_report_table.md
python3 -m bughouse.cli compare --baseline results/final_abl_nocf.jsonl \
  --candidate results/final_full.jsonl --out-json results/compare_nocf.json
python3 -m bughouse.cli compare --baseline results/final_abl_nostall.jsonl \
  --candidate results/final_full.jsonl --out-json results/compare_nostall.json
```

## Final gauntlet: 300 games per config, 100 per archetype

Archetype weights: `human_proxy 0.40`, `fsf_baseline 0.30`, `diverse 0.30`.
Every game alternates hero orientation and both teams' board pairings. All
games ended by checkmate except the opponent timeouts noted below. No game hit
the wall-clock cap.

### Per-archetype results

| Config | human proxy W/L/D | human Elo (95% CI) | FSF baseline W/L/D | FSF Elo (95% CI) | diverse W/L/D | diverse Elo (95% CI) |
|---|---|---|---|---|---|---|
| full | 96/4/0 | +532.5 [+384.9, +719.3] | 53/47/0 | +20.7 [-46.9, +88.7] | 98/2/0 | +638.2 [+449.3, +902.8] |
| abl_nocf | 93/7/0 | +438.3 [+319.0, +579.7] | 50/50/0 | +0.0 [-67.7, +67.7] | 96/4/0 | +532.5 [+384.9, +719.3] |
| abl_nostall | 87/13/0 | +324.7 [+230.4, +430.1] | 54/46/0 | +27.6 [-40.0, +95.7] | 94/6/0 | +465.0 [+338.4, +617.6] |

### Robust objective

| Config | Weighted Elo (95% CI) | Worst-class Elo | Robust objective |
|---|---|---|---|
| full | +410.7 +/- 191.2 | +20.7 (fsf_baseline) | +215.7 |
| abl_nocf | +335.1 +/- 147.3 | +0.0 (fsf_baseline) | +167.5 |
| abl_nostall | +277.6 +/- 120.2 | +27.6 (fsf_baseline) | +152.6 |

### Clocks, timeouts and illegal moves

| Config / archetype | avg remaining hero/opp | hero/opp timeouts | hero/opp illegal |
|---|---|---|---|
| full human_proxy | 2286 / 4112 ms | 0 / 0 | 0 / 0 |
| full fsf_baseline | 1591 / 3685 ms | 0 / 0 | 0 / 0 |
| full diverse | 2432 / 3769 ms | 0 / 0 | 0 / 0 |
| abl_nocf human_proxy | 2233 / 3694 ms | 0 / 0 | 0 / 0 |
| abl_nocf fsf_baseline | 1734 / 3711 ms | 0 / 1 | 0 / 0 |
| abl_nocf diverse | 2482 / 3782 ms | 0 / 0 | 0 / 0 |
| abl_nostall human_proxy | 2438 / 4015 ms | 0 / 0 | 0 / 0 |
| abl_nostall fsf_baseline | 1811 / 3851 ms | 0 / 2 | 0 / 0 |
| abl_nostall diverse | 2633 / 3812 ms | 0 / 0 | 0 / 0 |

Hero lost zero games on time in all 900 games. No illegal moves were recorded.

## Did the heuristics help?

### Counterfactual partner-piece valuation: supported

Full vs `abl_nocf` (counterfactual off, everything else identical):

* weighted Elo delta **+75.6 +/- 123.1** (95% CI), robust objective delta +48.1;
* human proxy **+94.2 +/- 212.0**;
* FSF baseline **+20.7 +/- 95.8**;
* diverse **+105.7 +/- 281.8**;
* no archetype regressed. All three point estimates improved.

The confidence intervals are wide at 100 games per class, so this is evidence
of a gain, not a precise size. Every class improved in this sample.

### Clock-aware sitting: net gain, not a universal win

Full vs `abl_nostall` (sitting off, counterfactual on):

* weighted Elo delta **+133.0 +/- 115.2** (95% CI), robust objective delta +63.1;
* human proxy **+207.9 +/- 194.8**;
* diverse **+173.2 +/- 266.3**;
* FSF baseline **-6.9 +/- 95.9**.

Sitting improved the weighted score, the robust objective, the human proxy and
the diverse pool. The FSF baseline point estimate fell by 6.9 Elo, far inside
the error bar. Per the no-regression rule, **this report does not claim that
sitting improves every opponent class**. It claims only that the full config
is better on the weighted/robust objective and on two of three classes in this
sample, while the FSF class change is not distinguishable from noise.

## SPSA tuning and rejection

SPSA tunes `w_cap`, `w_risk`, `window_cp`, `stall_feed_cp`,
`stall_time_adv_ms` with objective `0.5 * weighted Elo + 0.5 * worst-class Elo`.
Tuning on the old MultiPV-8 core was not used: that core was replaced after
validation showed MultiPV-8 lost too much depth.

Final-core tuning command:

```bash
python3 -m bughouse.cli tune --iterations 2 --games 6 --seed 20261226 \
  --workers 2 --initial-ms 3000 --inc-ms 80 --out results/spsa_run2.jsonl
```

Screening results: baseline objective **+156.0**; selected candidate **+222.3**
(`w_cap 0.65`, `w_risk 0.65`, `window_cp 113.6`, `stall_feed_cp 141.2`,
`stall_time_adv_ms 952.0`). Screening was 6 games per archetype, so the candidate
went to a fresh-seed validation (20 games per archetype, seed 777001):

| Config | human W/L/D | FSF W/L/D | diverse W/L/D | Weighted Elo | Worst | Robust |
|---|---|---|---|---|---|---|
| default weights | 19/1 | 11/9 | 20/0 | +381.7 | +33.2 | **+207.5** |
| SPSA-selected | 18/2 | 11/9 | 19/1 | +282.7 | +33.2 | +157.9 |

The selected weights did not improve the validation objective and lost one game
in both human proxy and diverse. They were **rejected**. The final gauntlet uses
the default weights: `w_cap = w_risk = 1.0`, `window_cp = 150`,
`stall_feed_cp = 200`, `stall_time_adv_ms = 700`, `multipv = 4`.

## Reliability note

The first `abl_nostall` attempt stopped after 184/300 games with
`TimeoutError: hero-seat2: timeout waiting for readyok` while many engines
started at once. Fix: startup sync timeout raised to 40 s, up to 3 attempts per
game on engine startup/IPC errors, and partial team cleanup. The rerun finished
all 300 games. The full and `abl_nocf` runs completed before this fix; it does
not change search or move choice. The partial failed log is not part of the
results above.

## Optional external opponents

An earlier smoke run with `--include-cecp` played 3 external CECP
Fairy-Stockfish games; all finished with 0 flags and 0 illegal moves after the
`ptell` clock fix. The final gauntlet includes the external UCI classical-eval
profile in `diverse`. Hivemind and CECP were not part of the final 900 games
(no local Hivemind binary; CECP is optional). Scripted noisy, dumper, staller
and MCTS-lite bots are included.

## Repos and website

* Engine: pushed to `tungsten-org-git/tungsten-bughouse-engine` on GitHub.
* Browser app: mirrored from the existing Hugging Face Space to
  `tungsten-org-git/tungsten-bughouse` on GitHub. GitHub Pages is enabled and
  returned HTTP 200 at <https://tungsten-org-git.github.io/tungsten-bughouse/>.
* Suite site: a **Tungsten Bughouse** card and GitHub/engine links were added
  to `tungsten-site/index.html`, and the site source was pushed to both the
  GitHub and Hugging Face mirrors (commit `1e8e321`). The live Cloudflare
  Workers site was not redeployed because this environment has no Cloudflare
  deployment credentials. A check of
  <https://tungsten-suite.tungsten-org.workers.dev/> after the push still did
  not show the card, so the public live site needs its normal deploy step.

## Limits

* 2 vCPU, 3 s + 80 ms per side, 100 games per archetype. Wilson intervals are
  wide; differences smaller than roughly 100-200 Elo are not resolved.
* Probe depths are shallow (1000 nodes); deltas are clamped.
* FSF baseline with the bughouse NNUE is strong: the full engine is near even
  with it (+20.7 Elo, CI includes 0) and much stronger against the human-proxy
  and diverse pools.
* The browser app uses its own in-browser AI. It is not connected to this
  Python/Fairy-Stockfish engine and does not call a server.
* The engine binaries and NNUE are not committed. Run `scripts/fetch_engine.sh`
  to get the exact pinned versions.
