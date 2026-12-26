"""Team builders: assemble the two partner seat agents for a team.

Supports swapped colors (orientation 0/1) and swapped board pairings
(which of the team's two engine instances sits on board 0 vs board 1).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import chess

from .agents import (
    ExternalCECPAgent,
    ExternalUCIAgent,
    HumanProxyAgent,
    MCTSLiteAgent,
    MaterialDumperAgent,
    NoisyPolicyAgent,
    PatientStallerAgent,
    ScriptedBrain,
    UCIOpponentConfig,
    CECPTeamLink,
)
from .coordinator import CoordinatorSeatAgent, EngineSettings, HeroWeights, TeamCoordinator
from .rules import team_orientation_seats


@dataclass
class TeamBuild:
    seats: Tuple[int, int]
    seat_agents: Dict[int, Any]
    closer: Callable[[], None]
    description: str
    components: Dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        try:
            self.closer()
        except Exception:
            pass


def build_hero_team(
    weights: HeroWeights,
    settings: EngineSettings,
    orientation: int,
    pairing: str = "straight",
    name: str = "hero",
) -> TeamBuild:
    seats = team_orientation_seats(orientation)
    ordered = seats if pairing == "straight" else (seats[1], seats[0])
    coord = TeamCoordinator(ordered, weights=weights, settings=settings)
    agents = {seat: CoordinatorSeatAgent(coord, seat) for seat in ordered}
    return TeamBuild(
        seats=seats,
        seat_agents=agents,
        closer=coord.close,
        description=f"{name}[orientation={orientation},pairing={pairing}]",
        components={"coordinator": coord},
    )


def _scripted_configs(spec: Dict[str, Any], seat: int) -> Any:
    configs = spec.get("configs")
    if configs:
        return configs[seat % len(configs)]
    return spec


def build_opponent_team(
    spec: Dict[str, Any],
    orientation: int,
    pairing: str,
    engine_path: str,
    nnue_path: Optional[str],
    seed: int,
) -> TeamBuild:
    """Build a two-seat opponent team from a profile spec."""
    seats = team_orientation_seats(orientation)
    ordered = seats if pairing == "straight" else (seats[1], seats[0])
    kind = spec.get("kind", "fsf_uci")
    params = dict(spec.get("params", {}))
    name = spec.get("name", kind)
    brain = ScriptedBrain(seed=seed, name=name)
    agents: Dict[int, Any] = {}
    closers: List[Callable[[], None]] = []

    def close_all() -> None:
        for fn in closers:
            try:
                fn()
            except Exception:
                pass

    if kind in ("fsf_uci", "external_uci"):
        # Allow either a single config or two per-instance configs so that
        # swapped board pairings are meaningful for asymmetric line-ups.
        configs = params.get("configs")
        for idx, seat in enumerate(ordered):
            cd = dict(configs[idx] if configs else params)
            eng = cd.get("engine_path", engine_path)
            nn = cd.get("nnue_path", nnue_path)
            if nn == "":
                nn = None
            cfg = UCIOpponentConfig(
                name=f"{name}-inst{idx}",
                engine_path=eng,
                nnue_path=nn,
                variant=cd.get("variant", "bughouse"),
                threads=int(cd.get("threads", 1)),
                hash_mb=int(cd.get("hash_mb", 16)),
                multipv=int(cd.get("multipv", 1)),
                options=dict(cd.get("options", {})),
                mode=cd.get("mode", "nodes"),
                nodes=int(cd.get("nodes", 3000)),
                movetime_ms=int(cd.get("movetime_ms", 50)),
                skill_level=cd.get("skill_level"),
            )
            agent = ExternalUCIAgent(cfg, seat)
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "external_cecp":
        link = CECPTeamLink() if params.get("link_partners", True) else None
        paths = params.get("paths")
        for idx, seat in enumerate(ordered):
            path = paths[idx] if paths else params.get("engine_path", engine_path)
            agent = ExternalCECPAgent(
                path,
                seat,
                name=f"{name}-inst{idx}",
                link=link,
                own_time_cs_offset=int(params.get("own_time_cs_offset", 0)),
            )
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "human_proxy":
        for seat in ordered:
            agent = HumanProxyAgent(
                brain,
                seat,
                engine_path=engine_path,
                nnue_path=nnue_path,
                hash_mb=int(params.get("hash_mb", 16)),
                name=name,
                swing_prob=float(params.get("swing_prob", 0.10)),
                base_noise=float(params.get("base_noise", 25.0)),
                capture_bias=float(params.get("capture_bias", 0.45)),
                stall_scale=float(params.get("stall_scale", 1.0)),
            )
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "noisy":
        for seat in ordered:
            agent = NoisyPolicyAgent(
                brain,
                seat,
                noise_cp=float(params.get("noise_cp", 140.0)),
                random_prob=float(params.get("random_prob", 0.06)),
            )
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "dumper":
        for seat in ordered:
            agent = MaterialDumperAgent(brain, seat)
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "staller":
        for seat in ordered:
            agent = PatientStallerAgent(brain, seat, noise_cp=float(params.get("noise_cp", 40.0)))
            agents[seat] = agent
            closers.append(agent.close)
    elif kind == "mcts":
        for seat in ordered:
            agent = MCTSLiteAgent(
                brain,
                seat,
                candidates=int(params.get("candidates", 8)),
                rollouts=int(params.get("rollouts", 3)),
                depth=int(params.get("depth", 3)),
                budget_ms=float(params.get("budget_ms", 45.0)),
            )
            agents[seat] = agent
            closers.append(agent.close)
    else:
        raise ValueError(f"unknown opponent kind: {kind!r}")

    return TeamBuild(
        seats=seats,
        seat_agents=agents,
        closer=close_all,
        description=f"{name}[kind={kind},orientation={orientation},pairing={pairing}]",
    )
