"""Command line interface for the bughouse team engine system.

Commands:
    selftest   - rules, clock, engine probe and cache checks
    smoke      - short smoke matches across opponent kinds
    gauntlet   - reproducible full gauntlet with Elo statistics
    tune       - SPSA weight tuning on a screening gauntlet
    report     - summarize/merge gauntlet JSONL files (optionally Markdown)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from .agents import DEFAULT_ENGINE, DEFAULT_NNUE
from .coordinator import EngineSettings, HeroWeights
from .gauntlet import (
    ARCHETYPE_WEIGHTS,
    DEFAULT_ENGINE_SETTINGS,
    build_profiles,
    compare_configs,
    format_comparison,
    format_summary,
    make_jobs,
    play_job,
    run_gauntlet,
    summarize_records,
)
from .spsa import run_spsa
from .selftest import run_selftest


def _weights_from_args(args: argparse.Namespace) -> HeroWeights:
    preset = getattr(args, "preset", "default")
    if preset == "default":
        w = HeroWeights()
    elif preset == "abl_nocf":
        w = HeroWeights.ablation_no_counterfactual()
    elif preset == "abl_nostall":
        w = HeroWeights.ablation_no_stall()
    elif preset == "abl_plain":
        w = HeroWeights.ablation_plain_fsf()
    elif preset == "tuned":
        w = HeroWeights()
    else:
        raise SystemExit(f"unknown preset: {preset}")
    wf = getattr(args, "weights_file", None)
    if wf:
        with open(wf, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "selected_weights" in data:
            data = data["selected_weights"]
        w = HeroWeights.from_dict(data)
    return w


def _engine_settings_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    s = dict(DEFAULT_ENGINE_SETTINGS)
    s["engine_path"] = args.engine_path
    s["nnue_path"] = args.nnue_path if args.nnue_path else None
    if getattr(args, "probe_nodes", None):
        s["probe_nodes"] = int(args.probe_nodes)
    if getattr(args, "max_main_nodes", None):
        s["max_main_nodes"] = int(args.max_main_nodes)
    return s


def cmd_selftest(args: argparse.Namespace) -> int:
    run_selftest(engine_path=args.engine_path, nnue_path=args.nnue_path)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    engine_settings = _engine_settings_from_args(args)
    profiles = build_profiles(
        engine_path=args.engine_path,
        nnue_path=args.nnue_path,
        external_uci_cmd=getattr(args, "external_uci_cmd", None),
        include_cecp=getattr(args, "include_cecp", False),
    )
    selected: List[Dict[str, Any]] = []
    wanted = [x.strip() for x in args.kinds.split(",") if x.strip()]
    for arch, plist in profiles.items():
        for prof in plist:
            if prof["name"] in wanted or prof["kind"] in wanted or "all" in wanted:
                selected.append(prof)
    if not selected:
        selected = [profiles["fsf_baseline"][0], profiles["human_proxy"][0], profiles["diverse"][0]]
    weights = _weights_from_args(args)
    total = 0
    bad = 0
    for i in range(args.games):
        for prof in selected:
            orientation = (total + i) % 2
            hero_pairing = "swapped" if (total % 2) else "straight"
            job = {
                "config": "smoke",
                "weights": weights.to_dict(),
                "engine_settings": engine_settings,
                "archetype": prof["archetype"],
                "profile": prof,
                "game_index": i,
                "seed": 1000 + total * 37 + i,
                "hero_orientation": orientation,
                "hero_pairing": hero_pairing,
                "opp_pairing": "swapped" if (total % 4 >= 2) else "straight",
                "initial_ms": args.initial_ms,
                "increment_ms": args.inc_ms,
                "max_board_plies": args.max_board_plies,
                "max_wall_s": args.max_wall_s,
            }
            rec = play_job(job)
            total += 1
            reason_ok = rec["reason"] in ("checkmate", "stalemate", "timeout", "adjudicated_draw", "max_wall")
            if rec["hero_illegal"] or rec["hero_agent_errors"] or rec["hero_timeouts"]:
                # hero timeouts matter; opponent timeouts are reported but not a smoke failure.
                bad += 1
            print(
                f"[smoke {total}] {prof['name']:<24} orient={orientation} hp={hero_pairing} "
                f"-> {rec['outcome']} ({rec['reason']}: {rec['detail']}) "
                f"plies={rec['plies']} wall={rec['wall_ms']:.0f}ms "
                f"rem(hero/opp)={rec['hero_avg_remaining_ms']:.0f}/{rec['opp_avg_remaining_ms']:.0f}ms "
                f"flags(H/O)={rec['hero_timeouts']}/{rec['opp_timeouts']} "
                f"illegal(H/O)={rec['hero_illegal']}/{rec['opp_illegal']} "
                f"fallbacks={rec['opp_fallbacks']}",
                flush=True,
            )
            if not reason_ok:
                bad += 1
    print(f"SMOKE DONE games={total} bad={bad}")
    return 1 if bad else 0


def cmd_gauntlet(args: argparse.Namespace) -> int:
    weights = _weights_from_args(args)
    engine_settings = _engine_settings_from_args(args)
    profiles = build_profiles(
        engine_path=args.engine_path,
        nnue_path=args.nnue_path,
        external_uci_cmd=getattr(args, "external_uci_cmd", None),
        include_cecp=getattr(args, "include_cecp", False),
        hivemind_cmd=getattr(args, "hivemind_cmd", None),
    )
    archetypes = [a.strip() for a in args.archetypes.split(",") if a.strip()]
    out = args.out
    if not out:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out = f"results/gauntlet_{args.config}_{ts}.jsonl"
    summary_path = args.summary
    if not summary_path:
        summary_path = os.path.splitext(out)[0] + "_summary.json"
    print(
        f"GAUNTLET config={args.config} preset={args.preset} games/archetype={args.games} seed={args.seed} "
        f"archetypes={archetypes} workers={args.workers} tc={args.initial_ms}+{args.inc_ms}ms",
        flush=True,
    )
    print(f"weights={json.dumps(weights.to_dict(), sort_keys=True)}", flush=True)
    records, summary = run_gauntlet(
        args.config,
        weights,
        engine_settings,
        games_per_archetype=args.games,
        seed=args.seed,
        out_jsonl=out,
        summary_json=summary_path,
        workers=args.workers,
        archetypes=archetypes,
        profiles=profiles,
        initial_ms=args.initial_ms,
        increment_ms=args.inc_ms,
        max_board_plies=args.max_board_plies,
        max_wall_s=args.max_wall_s,
        progress=not args.quiet,
    )
    print(format_summary(summary), flush=True)
    print(f"wrote {out} and {summary_path}", flush=True)
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    engine_settings = _engine_settings_from_args(args)
    profiles = build_profiles(
        engine_path=args.engine_path,
        nnue_path=args.nnue_path,
        external_uci_cmd=getattr(args, "external_uci_cmd", None),
        include_cecp=getattr(args, "include_cecp", False),
    )
    archetypes = [a.strip() for a in args.archetypes.split(",") if a.strip()]
    out = args.out or f"results/spsa_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    print(
        f"TUNE SPSA iterations={args.iterations} games/archetype={args.games} seed={args.seed} "
        f"archetypes={archetypes} workers={args.workers} tc={args.initial_ms}+{args.inc_ms}ms",
        flush=True,
    )
    result = run_spsa(
        iterations=args.iterations,
        games_per_archetype=args.games,
        seed=args.seed,
        engine_settings=engine_settings,
        profiles=profiles,
        archetypes=archetypes,
        out_jsonl=out,
        initial_ms=args.initial_ms,
        increment_ms=args.inc_ms,
        max_board_plies=args.max_board_plies,
        max_wall_s=args.max_wall_s,
        workers=args.workers,
        progress=True,
    )
    selected_path = os.path.splitext(out)[0] + "_selected_weights.json"
    with open(selected_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(f"selected weights: {json.dumps(result['selected_weights'], sort_keys=True)}")
    print(f"wrote {out} and {selected_path}")
    return 0


def _load_records(paths: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "outcome" in obj and "archetype" in obj:
                    records.append(obj)
    return records


def cmd_report(args: argparse.Namespace) -> int:
    records = _load_records(args.jsonl)
    summary = summarize_records(records, bootstrap=args.bootstrap)
    txt = format_summary(summary)
    print(txt)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        lines = ["# Gauntlet summary", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", "", "```", txt, "```", ""]
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base_summary = summarize_records(_load_records([args.baseline]), bootstrap=args.bootstrap)
    cand_summary = summarize_records(_load_records([args.candidate]), bootstrap=args.bootstrap)
    if len(base_summary["configs"]) != 1 or len(cand_summary["configs"]) != 1:
        raise SystemExit("compare expects one config per JSONL file")
    base_name, base = next(iter(base_summary["configs"].items()))
    cand_name, cand = next(iter(cand_summary["configs"].items()))
    comp = compare_configs(base, cand)
    comp["baseline_config"] = base_name
    comp["candidate_config"] = cand_name
    print(format_comparison(comp, base_name, cand_name))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(comp, f, indent=2, sort_keys=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bughouse", description="Bughouse team engine system")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_engine_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--engine-path", default=DEFAULT_ENGINE)
        sp.add_argument("--nnue-path", default=DEFAULT_NNUE)

    st = sub.add_parser("selftest", help="run rule/engine self-tests")
    add_engine_args(st)
    st.set_defaults(func=cmd_selftest)

    sm = sub.add_parser("smoke", help="run smoke matches")
    add_engine_args(sm)
    sm.add_argument("--games", type=int, default=1, help="rounds over selected opponent kinds")
    sm.add_argument("--kinds", default="all", help="comma list: all or opponent profile names/kinds")
    sm.add_argument("--preset", default="default")
    sm.add_argument("--weights-file", default=None)
    sm.add_argument("--external-uci-cmd", default=None)
    sm.add_argument("--include-cecp", action="store_true")
    sm.add_argument("--initial-ms", type=int, default=3000)
    sm.add_argument("--inc-ms", type=int, default=80)
    sm.add_argument("--max-board-plies", type=int, default=240)
    sm.add_argument("--max-wall-s", type=float, default=45.0)
    sm.add_argument("--probe-nodes", type=int, default=None)
    sm.add_argument("--max-main-nodes", type=int, default=None)
    sm.set_defaults(func=cmd_smoke)

    g = sub.add_parser("gauntlet", help="run reproducible gauntlet")
    add_engine_args(g)
    g.add_argument("--config", required=True, help="config label written into results")
    g.add_argument("--preset", default="default",
                   choices=["default", "abl_nocf", "abl_nostall", "abl_plain", "tuned"])
    g.add_argument("--weights-file", default=None)
    g.add_argument("--games", type=int, default=100, help="games per archetype")
    g.add_argument("--seed", type=int, default=20261226)
    g.add_argument("--archetypes", default="human_proxy,fsf_baseline,diverse")
    g.add_argument("--out", default=None)
    g.add_argument("--summary", default=None)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--initial-ms", type=int, default=3000)
    g.add_argument("--inc-ms", type=int, default=80)
    g.add_argument("--max-board-plies", type=int, default=240)
    g.add_argument("--max-wall-s", type=float, default=45.0)
    g.add_argument("--probe-nodes", type=int, default=None)
    g.add_argument("--max-main-nodes", type=int, default=None)
    g.add_argument("--external-uci-cmd", default=None)
    g.add_argument("--hivemind-cmd", default=None)
    g.add_argument("--include-cecp", action="store_true")
    g.add_argument("--quiet", action="store_true")
    g.set_defaults(func=cmd_gauntlet)

    t = sub.add_parser("tune", help="SPSA tuning on screening gauntlet")
    add_engine_args(t)
    t.add_argument("--iterations", type=int, default=3)
    t.add_argument("--games", type=int, default=6, help="screening games per archetype per evaluation")
    t.add_argument("--seed", type=int, default=20261226)
    t.add_argument("--archetypes", default="human_proxy,fsf_baseline,diverse")
    t.add_argument("--out", default=None)
    t.add_argument("--workers", type=int, default=1)
    t.add_argument("--initial-ms", type=int, default=3000)
    t.add_argument("--inc-ms", type=int, default=80)
    t.add_argument("--max-board-plies", type=int, default=240)
    t.add_argument("--max-wall-s", type=float, default=45.0)
    t.add_argument("--probe-nodes", type=int, default=None)
    t.add_argument("--max-main-nodes", type=int, default=None)
    t.add_argument("--external-uci-cmd", default=None)
    t.add_argument("--include-cecp", action="store_true")
    t.set_defaults(func=cmd_tune)

    r = sub.add_parser("report", help="summarize gauntlet JSONL files")
    r.add_argument("--jsonl", nargs="+", required=True)
    r.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument("--out-json", default=None)
    r.add_argument("--md", default=None)
    r.set_defaults(func=cmd_report)

    cp = sub.add_parser("compare", help="compare candidate vs baseline gauntlet JSONL")
    cp.add_argument("--baseline", required=True)
    cp.add_argument("--candidate", required=True)
    cp.add_argument("--bootstrap", type=int, default=1000)
    cp.add_argument("--out-json", default=None)
    cp.set_defaults(func=cmd_compare)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
