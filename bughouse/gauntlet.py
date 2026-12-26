"""Reproducible gauntlet runner and statistics.

Archetypes
----------
* human_proxy  (weight 0.40): FSF-backed tactical human-style attackers with
  sharp sacrifices, aggressive piece requests, tempo swings, time scrambles,
  and human-style stall/release reactions.
* fsf_baseline (weight 0.30): standalone Fairy-Stockfish (bughouse NNUE) with
  varied MultiPV / node budgets / standard UCI time management.
* diverse      (weight 0.30): noisy/randomized policy bots, hyper-aggressive
  material dumpers, patient stalling bots, an MCTS-lite bot, an external
  classical-eval UCI engine, plus an optional plugged external UCI/CECP engine.

Each game alternates colors (hero orientation 0/1) and both teams' board
pairings (straight/swapped). Results are written as JSONL; the summarizer
computes per-archetype Elo with Wilson 95% intervals, weighted Elo
(weighted mean +/- quadrature error bar), worst-case Elo, average time
remaining at game end, and timeout / illegal-move counts per team.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agents import DEFAULT_ENGINE, DEFAULT_NNUE
from .coordinator import EngineSettings, HeroWeights
from .match import Match, team_of_seat
from .rules import team_orientation_seats
from .teams import build_hero_team, build_opponent_team

ARCHETYPE_WEIGHTS: Dict[str, float] = {
    "human_proxy": 0.40,
    "fsf_baseline": 0.30,
    "diverse": 0.30,
}

DEFAULT_ENGINE_SETTINGS: Dict[str, Any] = {
    "engine_path": DEFAULT_ENGINE,
    "nnue_path": DEFAULT_NNUE,
    "threads": 1,
    "hash_mb": 16,
    "probe_nodes": 1000,
    "probe_value_clamp": 3000.0,
    "probe_delta_clamp": 1500.0,
    "nodes_per_ms": 6.0,
    "min_main_nodes": 2000,
    "max_main_nodes": 16000,
    "main_search_hard_timeout_s": 0.6,
    "probe_guard_ms": 140.0,
}


def build_profiles(
    engine_path: str = DEFAULT_ENGINE,
    nnue_path: Optional[str] = DEFAULT_NNUE,
    external_uci_cmd: Optional[str] = None,
    include_cecp: bool = False,
    hivemind_cmd: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return the opponent profile list for each archetype."""
    human: List[Dict[str, Any]] = [
        {
            "name": "human_sharp",
            "archetype": "human_proxy",
            "kind": "human_proxy",
            "params": {
                "swing_prob": 0.18,
                "base_noise": 35.0,
                "capture_bias": 0.70,
                "stall_scale": 0.6,
            },
        },
        {
            "name": "human_tempo",
            "archetype": "human_proxy",
            "kind": "human_proxy",
            "params": {
                "swing_prob": 0.08,
                "base_noise": 20.0,
                "capture_bias": 0.45,
                "stall_scale": 1.4,
            },
        },
    ]
    fsf_baseline: List[Dict[str, Any]] = [
        {
            "name": "fsf_mpv1_nodes",
            "archetype": "fsf_baseline",
            "kind": "fsf_uci",
            "params": {"multipv": 1, "mode": "nodes", "nodes": 2500, "hash_mb": 16},
        },
        {
            "name": "fsf_mpv3_nodes",
            "archetype": "fsf_baseline",
            "kind": "fsf_uci",
            "params": {"multipv": 3, "mode": "nodes", "nodes": 2400, "hash_mb": 32},
        },
        {
            "name": "fsf_clock_std",
            "archetype": "fsf_baseline",
            "kind": "fsf_uci",
            "params": {
                "multipv": 1,
                "mode": "clock",
                "hash_mb": 16,
                "options": {"Move Overhead": 15, "Slow Mover": 60},
            },
        },
    ]
    diverse: List[Dict[str, Any]] = [
        {
            "name": "noisy_medium",
            "archetype": "diverse",
            "kind": "noisy",
            "params": {"noise_cp": 120.0, "random_prob": 0.05},
        },
        {
            "name": "noisy_chaos",
            "archetype": "diverse",
            "kind": "noisy",
            "params": {"noise_cp": 260.0, "random_prob": 0.18},
        },
        {"name": "dumper_bot", "archetype": "diverse", "kind": "dumper", "params": {}},
        {
            "name": "staller_bot",
            "archetype": "diverse",
            "kind": "staller",
            "params": {"noise_cp": 40.0},
        },
        {
            "name": "mcts_lite",
            "archetype": "diverse",
            "kind": "mcts",
            "params": {"candidates": 8, "rollouts": 3, "depth": 3, "budget_ms": 45.0},
        },
        {
            "name": "external_uci_classical",
            "archetype": "diverse",
            "kind": "external_uci",
            "params": {
                "engine_path": engine_path,
                "nnue_path": "",
                "options": {"Use NNUE": False},
                "multipv": 2,
                "mode": "nodes",
                "nodes": 2500,
                "hash_mb": 16,
            },
        },
    ]
    if engine_path != DEFAULT_ENGINE or nnue_path != DEFAULT_NNUE:
        # Ensure profile engine paths follow CLI overrides.
        for group in (fsf_baseline,):
            for spec in group:
                spec.setdefault("params", {})["engine_path"] = engine_path
                spec["params"]["nnue_path"] = nnue_path
        for spec in diverse:
            if spec["kind"] == "external_uci":
                spec["params"]["engine_path"] = engine_path
    if external_uci_cmd:
        diverse.append(
            {
                "name": "external_plugged_uci",
                "archetype": "diverse",
                "kind": "external_uci",
                "params": {
                    "engine_path": external_uci_cmd,
                    "nnue_path": "",
                    "multipv": 1,
                    "mode": "clock",
                    "hash_mb": 64,
                },
            }
        )
    if hivemind_cmd:
        diverse.append(
            {
                "name": "hivemind_external",
                "archetype": "diverse",
                "kind": "external_uci",
                "params": {
                    "engine_path": hivemind_cmd,
                    "nnue_path": "",
                    "multipv": 1,
                    "mode": "clock",
                    "hash_mb": 64,
                },
            }
        )
    if include_cecp:
        diverse.append(
            {
                "name": "external_cecp_fsf",
                "archetype": "diverse",
                "kind": "external_cecp",
                "params": {
                    "engine_path": engine_path,
                    "link_partners": True,
                    "own_time_cs_offset": 80,
                },
            }
        )
    return {"human_proxy": human, "fsf_baseline": fsf_baseline, "diverse": diverse}


def make_jobs(
    config_name: str,
    weights: HeroWeights,
    engine_settings: Dict[str, Any],
    games_per_archetype: int,
    seed: int,
    profiles: Dict[str, List[Dict[str, Any]]],
    archetypes: Sequence[str],
    initial_ms: int = 3000,
    increment_ms: int = 80,
    max_board_plies: int = 240,
    max_wall_s: float = 45.0,
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for a_idx, arch in enumerate(archetypes):
        plist = profiles[arch]
        if not plist:
            raise ValueError(f"no profiles for archetype {arch}")
        for i in range(int(games_per_archetype)):
            prof = plist[i % len(plist)]
            orientation = i % 2
            hero_pairing = "straight" if ((i // 2) % 2 == 0) else "swapped"
            opp_pairing = "straight" if ((i // 4) % 2 == 0) else "swapped"
            game_seed = (int(seed) * 1000003 + a_idx * 100003 + i * 7919 + 17) & 0x7FFFFFFF
            jobs.append(
                {
                    "config": config_name,
                    "weights": weights.to_dict(),
                    "engine_settings": dict(engine_settings),
                    "archetype": arch,
                    "profile": prof,
                    "game_index": i,
                    "seed": game_seed,
                    "hero_orientation": orientation,
                    "hero_pairing": hero_pairing,
                    "opp_pairing": opp_pairing,
                    "initial_ms": int(initial_ms),
                    "increment_ms": int(increment_ms),
                    "max_board_plies": int(max_board_plies),
                    "max_wall_s": float(max_wall_s),
                }
            )
    return jobs


def play_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Play one gauntlet game. Runs inside a worker process."""
    weights = HeroWeights.from_dict(job["weights"])
    settings = EngineSettings(**job["engine_settings"])
    profile = job["profile"]
    hero_orientation = int(job["hero_orientation"])
    hero_seats = team_orientation_seats(hero_orientation)
    hero_team = team_of_seat(hero_seats[0])
    opp_orientation = 1 - hero_orientation
    hero = build_hero_team(
        weights,
        settings,
        hero_orientation,
        job["hero_pairing"],
        name=f"hero-{job['config']}",
    )
    opp = build_opponent_team(
        profile,
        opp_orientation,
        job["opp_pairing"],
        settings.engine_path,
        settings.nnue_path,
        seed=int(job["seed"]),
    )
    seat_agents: List[Any] = [None, None, None, None]
    for s, a in hero.seat_agents.items():
        seat_agents[s] = a
    for s, a in opp.seat_agents.items():
        seat_agents[s] = a
    if any(a is None for a in seat_agents):
        hero.close()
        opp.close()
        raise RuntimeError("seat agents incomplete")
    label = f"{job['config']}:{job['archetype']}:{profile['name']}:{job['game_index']}"
    match = Match(
        seat_agents,
        initial_ms=int(job["initial_ms"]),
        increment_ms=int(job["increment_ms"]),
        max_board_plies=int(job["max_board_plies"]),
        max_wall_s=float(job["max_wall_s"]),
        label=label,
    )
    try:
        res = match.play()
    finally:
        hero.close()
        opp.close()
    # Collect engine fallback counters when the opponent exposes them.
    opp_fallbacks = 0
    for a in opp.seat_agents.values():
        opp_fallbacks += int(getattr(a, "fallbacks", 0) or getattr(a, "_fallbacks", 0) or 0)
    hero_stats: Dict[str, Any] = {}
    coord = hero.components.get("coordinator")
    if coord is not None:
        try:
            hero_stats = coord.stats()
        except Exception:
            hero_stats = {}
    rec = make_record(job, res, hero_team, hero_seats, opp_orientation, opp_fallbacks, hero_stats)
    return rec


def make_record(
    job: Dict[str, Any],
    res: Dict[str, Any],
    hero_team: int,
    hero_seats: Tuple[int, int],
    opp_orientation: int,
    opp_fallbacks: int = 0,
    hero_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    winner_team = res["winner_team"]
    if winner_team is None:
        outcome = "draw"
        score = 0.5
    elif winner_team == hero_team:
        outcome = "win"
        score = 1.0
    else:
        outcome = "loss"
        score = 0.0
    opp_seats = tuple(s for s in range(4) if s not in hero_seats)
    remaining = res["remaining_ms"]
    hero_rem = [remaining[s] for s in hero_seats]
    opp_rem = [remaining[s] for s in opp_seats]
    reason = res["reason"]
    lost_seat = res["lost_seat"]
    lost_team = team_of_seat(lost_seat) if lost_seat is not None else None
    hero_timeouts = 1 if reason == "timeout" and lost_team == hero_team else 0
    opp_timeouts = 1 if reason == "timeout" and lost_team is not None and lost_team != hero_team else 0
    hero_illegal = 1 if reason == "illegal_move" and lost_team == hero_team else 0
    opp_illegal = 1 if reason == "illegal_move" and lost_team is not None and lost_team != hero_team else 0
    hero_errors = 1 if reason == "agent_error" and lost_team == hero_team else 0
    opp_errors = 1 if reason == "agent_error" and lost_team is not None and lost_team != hero_team else 0
    return {
        "config": job["config"],
        "weights": job["weights"],
        "engine_settings": job["engine_settings"],
        "archetype": job["archetype"],
        "opponent": job["profile"]["name"],
        "opp_kind": job["profile"].get("kind", ""),
        "game_index": job["game_index"],
        "seed": job["seed"],
        "hero_orientation": job["hero_orientation"],
        "hero_pairing": job["hero_pairing"],
        "opp_pairing": job["opp_pairing"],
        "opp_orientation": opp_orientation,
        "hero_team": hero_team,
        "hero_seats": list(hero_seats),
        "winner_team": winner_team,
        "winner_seat": res["winner_seat"],
        "outcome": outcome,
        "score": score,
        "reason": reason,
        "detail": res["detail"],
        "lost_seat": lost_seat,
        "plies": res["plies"],
        "total_plies": res["total_plies"],
        "moves": res["moves"],
        "wall_ms": res["wall_ms"],
        "remaining_ms": remaining,
        "hero_remaining_ms": hero_rem,
        "opp_remaining_ms": opp_rem,
        "hero_avg_remaining_ms": sum(hero_rem) / len(hero_rem),
        "opp_avg_remaining_ms": sum(opp_rem) / len(opp_rem),
        "timeouts": res["timeouts"],
        "illegal_moves": res["illegal_moves"],
        "agent_errors": res["agent_errors"],
        "hero_timeouts": hero_timeouts,
        "opp_timeouts": opp_timeouts,
        "hero_illegal": hero_illegal,
        "opp_illegal": opp_illegal,
        "hero_agent_errors": hero_errors,
        "opp_agent_errors": opp_errors,
        "opp_fallbacks": opp_fallbacks,
        "hero_stats": hero_stats or {},
        "max_board_plies": job["max_board_plies"],
        "initial_ms": job["initial_ms"],
        "increment_ms": job["increment_ms"],
    }


# --------------------------------------------------------------------------- stats
def elo_from_p(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return 400.0 * math.log10(p / (1.0 - p))


def elo_from_scores(scores: Sequence[float]) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    s = sum(scores)
    # Smoothed score keeps the estimate finite for 0% and 100% results.
    p = (s + 0.5) / (n + 1.0)
    return elo_from_p(p)


def elo_with_ci(
    scores: Sequence[float], bootstrap: int = 1000, seed: int = 12345
) -> Tuple[float, float, float]:
    """Return (elo, ci_low, ci_high).

    Uses a Wilson 95% score interval on the mean game score (draw = 0.5,
    win = 1, loss = 0) transformed to the Elo scale. The Wilson interval
    stays meaningful at 0% and 100% and is conservative for draws. The
    ``bootstrap`` argument is kept for API compatibility.
    """
    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = elo_from_scores(scores)
    p_hat = sum(scores) / n
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)) / denom
    lo_p = max(0.0, center - half)
    hi_p = min(1.0, center + half)
    # Clamp boundaries to the same smoothing used for the point estimate.
    lo_p = max((0.5) / (n + 1.0), min(1.0 - 0.5 / (n + 1.0), lo_p))
    hi_p = max((0.5) / (n + 1.0), min(1.0 - 0.5 / (n + 1.0), hi_p))
    lo = elo_from_p(lo_p)
    hi = elo_from_p(hi_p)
    return point, lo, hi


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def summarize_records(
    records: Sequence[Dict[str, Any]],
    archetype_weights: Optional[Dict[str, float]] = None,
    bootstrap: int = 1000,
) -> Dict[str, Any]:
    weights_map = archetype_weights or ARCHETYPE_WEIGHTS
    by_config: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_config.setdefault(rec["config"], []).append(rec)
    out_configs: Dict[str, Any] = {}
    for config, recs in by_config.items():
        by_arch: Dict[str, List[Dict[str, Any]]] = {}
        for rec in recs:
            by_arch.setdefault(rec["archetype"], []).append(rec)
        arch_stats: Dict[str, Any] = {}
        for arch, arecs in sorted(by_arch.items()):
            n = len(arecs)
            wins = sum(1 for r in arecs if r["outcome"] == "win")
            losses = sum(1 for r in arecs if r["outcome"] == "loss")
            draws = sum(1 for r in arecs if r["outcome"] == "draw")
            scores = [float(r["score"]) for r in arecs]
            seed = zlib.crc32(f"{config}|{arch}".encode()) & 0x7FFFFFFF
            elo, lo, hi = elo_with_ci(scores, bootstrap=bootstrap, seed=seed)
            reasons: Dict[str, int] = {}
            for r in arecs:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            arch_stats[arch] = {
                "games": n,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "win_rate": wins / n if n else 0.0,
                "score_rate": sum(scores) / n if n else 0.0,
                "elo": elo,
                "elo_ci_low": lo,
                "elo_ci_high": hi,
                "elo_err": 0.5 * (hi - lo),
                "avg_hero_remaining_ms": sum(r["hero_avg_remaining_ms"] for r in arecs) / n,
                "avg_opp_remaining_ms": sum(r["opp_avg_remaining_ms"] for r in arecs) / n,
                "avg_wall_ms": sum(r["wall_ms"] for r in arecs) / n,
                "avg_total_plies": sum(r["total_plies"] for r in arecs) / n,
                "hero_timeouts": sum(r["hero_timeouts"] for r in arecs),
                "opp_timeouts": sum(r["opp_timeouts"] for r in arecs),
                "hero_illegal": sum(r["hero_illegal"] for r in arecs),
                "opp_illegal": sum(r["opp_illegal"] for r in arecs),
                "hero_agent_errors": sum(r["hero_agent_errors"] for r in arecs),
                "opp_agent_errors": sum(r["opp_agent_errors"] for r in arecs),
                "opp_fallbacks": sum(r.get("opp_fallbacks", 0) for r in arecs),
                "reasons": reasons,
            }
        present = [a for a in arch_stats if a in weights_map]
        wsum = sum(weights_map[a] for a in present) or 1.0
        weighted_elo = sum(weights_map[a] * arch_stats[a]["elo"] for a in present) / wsum
        weighted_err = math.sqrt(
            sum((weights_map[a] * arch_stats[a]["elo_err"]) ** 2 for a in present)
        ) / wsum if present else 0.0
        worst_arch = min(present, key=lambda a: arch_stats[a]["elo"]) if present else None
        worst_elo = arch_stats[worst_arch]["elo"] if worst_arch else 0.0
        out_configs[config] = {
            "games": len(recs),
            "archetypes": arch_stats,
            "weighted_elo": weighted_elo,
            "weighted_elo_err": weighted_err,
            "worst_archetype": worst_arch,
            "worst_elo": worst_elo,
            "robust_objective": 0.5 * weighted_elo + 0.5 * worst_elo,
            "weights_used": (recs[0].get("weights") if recs else None),
        }
    return {
        "generated_at": time.time(),
        "archetype_weights": weights_map,
        "configs": out_configs,
    }


def compare_configs(
    base: Dict[str, Any], cand: Dict[str, Any]
) -> Dict[str, Any]:
    """Compare two per-config summaries (per-archetype Elo deltas + regression flags)."""
    out: Dict[str, Any] = {"archetypes": {}}
    all_ok = True
    for arch in sorted(set(base["archetypes"]) | set(cand["archetypes"])):
        b = base["archetypes"].get(arch)
        c = cand["archetypes"].get(arch)
        if not b or not c:
            continue
        delta = float(c["elo"]) - float(b["elo"])
        err = math.sqrt(float(b["elo_err"]) ** 2 + float(c["elo_err"]) ** 2)
        regressed = delta < 0.0
        significant_regression = (delta + err) < 0.0
        if regressed:
            all_ok = False
        out["archetypes"][arch] = {
            "base_elo": float(b["elo"]),
            "cand_elo": float(c["elo"]),
            "delta_elo": delta,
            "combined_err_95": err,
            "regressed": regressed,
            "significant_regression": significant_regression,
        }
    dw = float(cand["weighted_elo"]) - float(base["weighted_elo"])
    dw_err = math.sqrt(
        float(base["weighted_elo_err"]) ** 2 + float(cand["weighted_elo_err"]) ** 2
    )
    dr = float(cand["robust_objective"]) - float(base["robust_objective"])
    out["weighted_delta_elo"] = dw
    out["weighted_delta_err_95"] = dw_err
    out["robust_delta"] = dr
    out["no_class_regressed"] = all_ok
    out["improves_and_no_regression"] = all_ok and dw > 0.0 and dr > 0.0
    return out


def format_comparison(comp: Dict[str, Any], base_name: str, cand_name: str) -> str:
    lines = [f"comparison: {cand_name} vs baseline {base_name}"]
    lines.append(
        f"weighted Elo delta {comp['weighted_delta_elo']:+.1f} +/- {comp['weighted_delta_err_95']:.1f} (95% CI)"
        f" | robust objective delta {comp['robust_delta']:+.1f}"
        f" | no class regressed: {comp['no_class_regressed']}"
    )
    for arch, a in comp["archetypes"].items():
        lines.append(
            f"  {arch:<13} delta Elo {a['delta_elo']:+.1f} +/- {a['combined_err_95']:.1f}"
            f" ({a['base_elo']:+.1f} -> {a['cand_elo']:+.1f}) regressed={a['regressed']}"
        )
    return "\n".join(lines)


def format_summary(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    for config, c in summary["configs"].items():
        lines.append(f"=== config: {config} ({c['games']} games) ===")
        lines.append(
            f"weighted Elo: {c['weighted_elo']:+.1f} +/- {1.96 * c['weighted_elo_err']:.1f} (95% CI)"
            f" | worst-class Elo: {c['worst_elo']:+.1f} ({c['worst_archetype']})"
            f" | robust objective: {c['robust_objective']:+.1f}"
        )
        for arch, a in c["archetypes"].items():
            lines.append(
                f"  {arch:<13} n={a['games']:<4} W/L/D={a['wins']}/{a['losses']}/{a['draws']}"
                f" score={a['score_rate']:.3f} Elo={a['elo']:+.1f} [{a['elo_ci_low']:+.1f}, {a['elo_ci_high']:+.1f}]"
                f" avg_rem(hero/opp)={a['avg_hero_remaining_ms']:.0f}/{a['avg_opp_remaining_ms']:.0f}ms"
                f" TO(hero/opp)={a['hero_timeouts']}/{a['opp_timeouts']}"
                f" illegal(hero/opp)={a['hero_illegal']}/{a['opp_illegal']}"
                f" avg_wall={a['avg_wall_ms']:.0f}ms plies={a['avg_total_plies']:.0f}"
            )
            lines.append(f"      reasons: {a['reasons']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- runner
def _play_job_with_retry(job: Dict[str, Any], attempts: int = 3) -> Dict[str, Any]:
    """Play a job, retrying once or twice on engine startup/IPC failures."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            return play_job(job)
        except (TimeoutError, RuntimeError, OSError, BrokenPipeError) as exc:
            last_exc = exc
            if attempt < attempts:
                time.sleep(1.0)
    assert last_exc is not None
    raise last_exc


def run_jobs(
    jobs: Sequence[Dict[str, Any]],
    workers: int = 1,
    out_jsonl: Optional[str] = None,
    progress: bool = True,
) -> List[Dict[str, Any]]:
    if out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
        fout = open(out_jsonl, "w", encoding="utf-8")
    else:
        fout = None
    records: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    try:
        if workers <= 1:
            for idx, job in enumerate(jobs):
                rec = _play_job_with_retry(job)
                records.append(rec)
                if fout:
                    fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    fout.flush()
                if progress:
                    print(
                        f"[{idx + 1}/{len(jobs)}] {job['config']} {job['archetype']} "
                        f"{job['profile']['name']} g{job['game_index']} -> {rec['outcome']} "
                        f"({rec['reason']}, {rec['total_plies']} plies, {rec['wall_ms']:.0f}ms, elapsed {time.monotonic() - t0:.0f}s)",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_play_job_with_retry, job): job for job in jobs}
                done = 0
                for fut in as_completed(futs):
                    job = futs[fut]
                    rec = fut.result()
                    done += 1
                    records.append(rec)
                    if fout:
                        fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        fout.flush()
                    if progress:
                        print(
                            f"[{done}/{len(jobs)}] {job['config']} {job['archetype']} "
                            f"{job['profile']['name']} g{job['game_index']} -> {rec['outcome']} "
                            f"({rec['reason']}, {rec['total_plies']} plies, {rec['wall_ms']:.0f}ms, elapsed {time.monotonic() - t0:.0f}s)",
                            flush=True,
                        )
    finally:
        if fout:
            fout.close()
    return records


def run_gauntlet(
    config_name: str,
    weights: HeroWeights,
    engine_settings: Dict[str, Any],
    games_per_archetype: int = 100,
    seed: int = 20261226,
    out_jsonl: Optional[str] = None,
    summary_json: Optional[str] = None,
    workers: int = 1,
    archetypes: Optional[Sequence[str]] = None,
    profiles: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    initial_ms: int = 3000,
    increment_ms: int = 80,
    max_board_plies: int = 240,
    max_wall_s: float = 45.0,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    archs = list(archetypes) if archetypes else list(ARCHETYPE_WEIGHTS.keys())
    profs = profiles if profiles is not None else build_profiles(
        engine_path=engine_settings.get("engine_path", DEFAULT_ENGINE),
        nnue_path=engine_settings.get("nnue_path", DEFAULT_NNUE),
    )
    jobs = make_jobs(
        config_name,
        weights,
        engine_settings,
        games_per_archetype,
        seed,
        profs,
        archs,
        initial_ms=initial_ms,
        increment_ms=increment_ms,
        max_board_plies=max_board_plies,
        max_wall_s=max_wall_s,
    )
    records = run_jobs(jobs, workers=workers, out_jsonl=out_jsonl, progress=progress)
    summary = summarize_records(records)
    if summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(summary_json)), exist_ok=True)
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    return records, summary


def evaluate_config_quick(
    weights: HeroWeights,
    games_per_archetype: int,
    seed: int,
    engine_settings: Dict[str, Any],
    profiles: Dict[str, List[Dict[str, Any]]],
    archetypes: Sequence[str],
    initial_ms: int = 3000,
    increment_ms: int = 80,
    max_board_plies: int = 240,
    max_wall_s: float = 45.0,
    config_name: str = "eval",
    out_jsonl: Optional[str] = None,
    workers: int = 1,
    progress: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    jobs = make_jobs(
        config_name,
        weights,
        engine_settings,
        games_per_archetype,
        seed,
        profiles,
        archetypes,
        initial_ms=initial_ms,
        increment_ms=increment_ms,
        max_board_plies=max_board_plies,
        max_wall_s=max_wall_s,
    )
    records = run_jobs(jobs, workers=workers, out_jsonl=out_jsonl, progress=progress)
    summary = summarize_records(records)
    return records, summary
