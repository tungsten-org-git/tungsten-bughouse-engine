"""SPSA derivative-free tuning of scalar Hero weights.

Objective: robust Elo over the weighted gauntlet:
    J(theta) = 0.5 * weighted_Elo(theta) + 0.5 * worst_archetype_Elo(theta)
where each evaluation runs a screening gauntlet over all three archetypes
(human_proxy, fsf_baseline, diverse). Every evaluation is logged with its
per-archetype Elo, win/loss/draw and per-game outcomes so the tuning run is
reproducible. Final weight selection must still be validated on the full
100-games-per-archetype gauntlet; this module only proposes the tuned vector.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .coordinator import HeroWeights
from .gauntlet import (
    ARCHETYPE_WEIGHTS,
    DEFAULT_ENGINE_SETTINGS,
    build_profiles,
    evaluate_config_quick,
    summarize_records,
)

# name, lower bound, upper bound, default value
TUNE_SPACE: List[Tuple[str, float, float, float]] = [
    ("w_cap", 0.0, 2.5, 1.0),
    ("w_risk", 0.0, 2.5, 1.0),
    ("window_cp", 60.0, 320.0, 150.0),
    ("stall_feed_cp", 80.0, 500.0, 200.0),
    ("stall_time_adv_ms", 200.0, 2000.0, 700.0),
]


def x_from_weights(weights: HeroWeights) -> List[float]:
    xs: List[float] = []
    for name, lo, hi, _default in TUNE_SPACE:
        val = float(getattr(weights, name))
        xs.append(max(0.0, min(1.0, (val - lo) / (hi - lo))))
    return xs


def weights_from_x(x: Sequence[float], base: Optional[HeroWeights] = None) -> HeroWeights:
    w = HeroWeights.from_dict((base or HeroWeights()).to_dict())
    for (name, lo, hi, _default), xi in zip(TUNE_SPACE, x):
        xc = max(0.0, min(1.0, float(xi)))
        val = lo + xc * (hi - lo)
        if name in ("stall_time_adv_ms", "window_cp", "stall_feed_cp"):
            val = float(val)
        setattr(w, name, val)
    return w


def x_to_dict(x: Sequence[float]) -> Dict[str, float]:
    return {name: round(lo + max(0.0, min(1.0, xi)) * (hi - lo), 4) for (name, lo, hi, _d), xi in zip(TUNE_SPACE, x)}


def _compact_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keys = (
        "archetype",
        "opponent",
        "outcome",
        "reason",
        "score",
        "total_plies",
        "wall_ms",
        "hero_avg_remaining_ms",
        "hero_timeouts",
        "opp_timeouts",
        "hero_illegal",
        "opp_illegal",
    )
    return [{k: r.get(k) for k in keys} for r in records]


def run_spsa(
    iterations: int = 3,
    games_per_archetype: int = 6,
    seed: int = 20261226,
    engine_settings: Optional[Dict[str, Any]] = None,
    profiles: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    archetypes: Optional[Sequence[str]] = None,
    out_jsonl: str = "results/spsa.jsonl",
    initial_ms: int = 3000,
    increment_ms: int = 80,
    max_board_plies: int = 240,
    max_wall_s: float = 45.0,
    workers: int = 1,
    a: float = 0.16,
    c: float = 0.14,
    alpha: float = 0.602,
    gamma: float = 0.101,
    A: float = 5.0,
    progress: bool = True,
) -> Dict[str, Any]:
    settings = dict(engine_settings or DEFAULT_ENGINE_SETTINGS)
    profs = profiles or build_profiles(
        engine_path=settings.get("engine_path"),
        nnue_path=settings.get("nnue_path"),
    )
    archs = list(archetypes) if archetypes else list(ARCHETYPE_WEIGHTS.keys())
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    log_f = open(out_jsonl, "w", encoding="utf-8")
    rng = random.Random(int(seed))
    base_weights = HeroWeights()
    x = x_from_weights(base_weights)
    dims = len(TUNE_SPACE)
    eval_counter = 0

    def log(entry: Dict[str, Any]) -> None:
        log_f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        log_f.flush()

    def evaluate(xvec: Sequence[float], tag: str, iteration: int, eval_seed: int) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
        nonlocal eval_counter
        eval_counter += 1
        w = weights_from_x(xvec, base_weights)
        cfg_name = f"spsa_{tag}_{iteration}_{eval_counter}"
        t0 = time.monotonic()
        recs, summ = evaluate_config_quick(
            w,
            games_per_archetype=games_per_archetype,
            seed=eval_seed,
            engine_settings=settings,
            profiles=profs,
            archetypes=archs,
            initial_ms=initial_ms,
            increment_ms=increment_ms,
            max_board_plies=max_board_plies,
            max_wall_s=max_wall_s,
            config_name=cfg_name,
            out_jsonl=None,
            workers=workers,
            progress=False,
        )
        cstat = summ["configs"][cfg_name]
        obj = float(cstat["robust_objective"])
        entry = {
            "type": "evaluation",
            "tag": tag,
            "iteration": iteration,
            "eval_index": eval_counter,
            "seed": eval_seed,
            "x": x_to_dict(xvec),
            "weights": w.to_dict(),
            "objective": obj,
            "weighted_elo": cstat["weighted_elo"],
            "weighted_elo_err": cstat["weighted_elo_err"],
            "worst_elo": cstat["worst_elo"],
            "worst_archetype": cstat["worst_archetype"],
            "summary": summ,
            "records": _compact_records(recs),
            "elapsed_s": time.monotonic() - t0,
        }
        log(entry)
        if progress:
            arch_txt = " ".join(
                f"{a}:{cstat['archetypes'][a]['wins']}-{cstat['archetypes'][a]['losses']}-{cstat['archetypes'][a]['draws']}@{cstat['archetypes'][a]['elo']:+.0f}"
                for a in archs
                if a in cstat["archetypes"]
            )
            print(
                f"[spsa] iter {iteration} {tag:<6} obj={obj:+.1f} weighted={cstat['weighted_elo']:+.1f} worst={cstat['worst_elo']:+.1f}"
                f" ({cstat['worst_archetype']}) {arch_txt} elapsed={entry['elapsed_s']:.0f}s",
                flush=True,
            )
        return obj, summ, recs

    baseline_obj, baseline_summ, _ = evaluate(x, "base", 0, seed + 999)
    best_x = list(x)
    best_obj = baseline_obj
    history: List[Dict[str, Any]] = [
        {"iteration": 0, "tag": "base", "objective": baseline_obj, "x": x_to_dict(x)}
    ]
    for k in range(int(iterations)):
        delta = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(dims)]
        c_k = c / ((k + 1) ** gamma)
        a_k = a / ((k + 1 + A) ** alpha)
        x_plus = [max(0.02, min(0.98, xi + c_k * di)) for xi, di in zip(x, delta)]
        x_minus = [max(0.02, min(0.98, xi - c_k * di)) for xi, di in zip(x, delta)]
        eval_seed = seed + k * 1009 + 313  # common random numbers for both sides
        j_plus, _, _ = evaluate(x_plus, "plus", k + 1, eval_seed)
        j_minus, _, _ = evaluate(x_minus, "minus", k + 1, eval_seed)
        ghat: List[float] = []
        for di in delta:
            ghat.append((j_plus - j_minus) / (2.0 * c_k * di))
        x_new = [max(0.02, min(0.98, xi + a_k * gi)) for xi, gi in zip(x, ghat)]
        x = x_new
        history.append(
            {
                "iteration": k + 1,
                "delta": delta,
                "x_plus": x_to_dict(x_plus),
                "x_minus": x_to_dict(x_minus),
                "j_plus": j_plus,
                "j_minus": j_minus,
                "gradient": ghat,
                "x_new": x_to_dict(x),
                "a_k": a_k,
                "c_k": c_k,
            }
        )
        # Track the best evaluated point by screening objective.
        if j_plus > best_obj and j_plus >= j_minus:
            best_obj = j_plus
            best_x = list(x_plus)
        elif j_minus > best_obj:
            best_obj = j_minus
            best_x = list(x_minus)
        log({"type": "iteration", **history[-1]})
    final_x = list(x)
    final_obj, final_summ, _ = evaluate(final_x, "final", iterations + 1, seed + 7777)
    if final_obj >= best_obj:
        best_obj = final_obj
        best_x = list(final_x)
    best_weights = weights_from_x(best_x, base_weights)
    result = {
        "seed": seed,
        "iterations": int(iterations),
        "games_per_archetype": int(games_per_archetype),
        "archetypes": archs,
        "baseline_x": x_to_dict(x_from_weights(base_weights)),
        "baseline_objective": baseline_obj,
        "final_x": x_to_dict(final_x),
        "final_objective": final_obj,
        "selected_x": x_to_dict(best_x),
        "selected_weights": best_weights.to_dict(),
        "selected_screening_objective": best_obj,
        "history": history,
    }
    log({"type": "result", **result})
    log_f.close()
    if progress:
        print(
            f"[spsa] selected x={result['selected_x']} screening_obj={best_obj:+.1f} (baseline {baseline_obj:+.1f})",
            flush=True,
        )
    return result
