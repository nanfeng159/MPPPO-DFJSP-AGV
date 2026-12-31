"""Configurable MPPPO implementation for reproducible parameter experiments.

This module follows the training logic of PPO_noisy.py, while making all
experiment-sensitive parameters explicit and isolating every run's outputs.
The shop-floor simulator and dispatching rules are reused unchanged from
Job_shop.py and Instance_Generator.py.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / 'Job_shop.py').exists():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / 'Job_shop.py').exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Instance_Generator import instance_generator  # noqa: E402
from Job_shop import Situation  # noqa: E402
from color_noisy import generate_colored_noise  # noqa: E402

SCRIPT_VERSION = "2026-08-03-v3-unicode-save"


def _safe_weighted_sample(probabilities: np.ndarray, sample_size: int) -> np.ndarray:
    """Sample indices robustly without NumPy choice's strict sum(p)==1 check.

    The input may contain float32 round-off, NaN, inf, or all-zero values.
    A cumulative distribution is constructed in float64; if it is invalid,
    uniform sampling is used.
    """
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    n = int(p.size)
    if n <= 0:
        raise ValueError("Cannot sample from an empty probability vector.")
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    p = np.maximum(p, 0.0)
    total = float(p.sum(dtype=np.float64))
    if (not math.isfinite(total)) or total <= 0.0:
        return np.random.randint(0, n, size=sample_size, dtype=np.int64)

    p /= total
    cdf = np.cumsum(p, dtype=np.float64)
    if (not np.all(np.isfinite(cdf))) or float(cdf[-1]) <= 0.0:
        return np.random.randint(0, n, size=sample_size, dtype=np.int64)
    cdf /= float(cdf[-1])
    cdf[-1] = 1.0
    draws = np.random.random(sample_size)
    indices = np.searchsorted(cdf, draws, side="right")
    return np.clip(indices, 0, n - 1).astype(np.int64, copy=False)


InstanceTuple = Tuple[
    list, list, list, int, list, dict, int, int, np.ndarray, list, int, int, float
]


@dataclass(frozen=True)
class EnvironmentConfig:
    machines: int = 10
    agvs: int = 5
    new_jobs: int = 20
    arrival_mean: float = 50.0


@dataclass(frozen=True)
class MPPPOConfig:
    # Network and PPO parameters used in the paper/code.
    hidden_dim: int = 100
    actor_lr: float = 1e-3
    critic_lr: float = 3e-3
    gamma: float = 0.999
    clip_eps: float = 0.2
    update_epochs: int = 10
    max_grad_norm: float = 0.5
    memory_episodes: int = 9
    batch_size_factor: float = 2.0

    # Proposed exploration mechanism.
    use_resblock: bool = True
    use_colored_noise: bool = True
    noise_beta: float = 0.5
    noise_scale: float = 1.0
    noise_during_update: bool = True

    # Prioritized replay settings retained from the original implementation.
    use_per: bool = True
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_convergence_updates: int = 2000
    per_repeats: int = 1

    # Reproducible training/evaluation protocol.
    max_episodes: int = 3000
    eval_interval: int = 100
    validation_instances: int = 20
    eval_repeats: int = 3
    deterministic_eval: bool = True
    regenerate_train_instance_each_episode: bool = False


@dataclass
class EpisodeResult:
    mean_tardiness: float
    reward: float
    job_states: List[np.ndarray]
    job_actions: List[int]
    job_probs: List[float]
    machine_states: List[np.ndarray]
    machine_actions: List[int]
    machine_probs: List[float]
    agv_states: List[np.ndarray]
    agv_actions: List[int]
    agv_probs: List[float]
    rewards: List[float]


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and Torch together."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_instance(env: EnvironmentConfig, seed: int) -> InstanceTuple:
    """Generate one instance with a fully controlled random seed."""
    set_global_seed(seed)
    return instance_generator(
        M_num=env.machines,
        Total_AGV=env.agvs,
        New_insert=env.new_jobs,
        E_ave=env.arrival_mean,
        reload_filename=None,
    )


def clone_instance(instance: InstanceTuple) -> InstanceTuple:
    """Protect fixed instances from accidental mutation."""
    return copy.deepcopy(instance)


class ConfigurableActor(nn.Module):
    def __init__(self, n_states: int, n_actions: int, cfg: MPPPOConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.fc1 = nn.Linear(n_states, h)
        self.fc2 = nn.Linear(h, h)
        if cfg.use_resblock:
            self.fc3 = nn.Linear(h, h)
            self.fc4 = nn.Linear(h, h)
            self.fc5 = nn.Linear(h, h)
        self.action_head = nn.Linear(h, n_actions)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x1))
        if not self.cfg.use_resblock:
            return x2

        # Same residual topology as PPO_noisy.py / PPO_ResBlock.py.
        x3 = F.relu(self.fc3(x2))
        x4 = F.relu(x3 + x1)
        x5 = F.relu(x4 + x1)
        x6 = F.relu(self.fc4(x5))
        x7 = F.relu(self.fc5(x6))
        x8 = F.relu(x7 + x5)
        return F.relu(x8 + x5)

    def forward(self, x: torch.Tensor, inject_noise: Optional[bool] = None) -> torch.Tensor:
        h = self._features(x)
        if inject_noise is None:
            inject_noise = self.training and self.cfg.use_colored_noise
        if inject_noise and self.cfg.use_colored_noise and self.cfg.noise_scale != 0:
            noise = generate_colored_noise(h.shape[-1], self.cfg.noise_beta)
            noise_t = torch.as_tensor(noise, dtype=h.dtype, device=h.device).unsqueeze(0)
            h = h + self.cfg.noise_scale * noise_t
        return F.softmax(self.action_head(h), dim=1)


class ConfigurableCritic(nn.Module):
    def __init__(self, n_states: int, cfg: MPPPOConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.fc1 = nn.Linear(n_states, h)
        self.fc2 = nn.Linear(h, h)
        if cfg.use_resblock:
            self.fc3 = nn.Linear(h, h)
            self.fc4 = nn.Linear(h, h)
            self.fc5 = nn.Linear(h, h)
        self.value_head = nn.Linear(h, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x1))
        if not self.cfg.use_resblock:
            h = x2
        else:
            x3 = F.relu(self.fc3(x2))
            x4 = F.relu(x3 + x1)
            x5 = F.relu(x4 + x1)
            x6 = F.relu(self.fc4(x5))
            x7 = F.relu(self.fc5(x6))
            x8 = F.relu(x7 + x5)
            h = F.relu(x8 + x5)
        return self.value_head(h)


class PPOAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        operation_count: int,
        cfg: MPPPOConfig,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.n_actions = n_actions
        self.batch_size = max(1, int(round(cfg.batch_size_factor * operation_count)))
        self.capacity = cfg.memory_episodes * operation_count

        self.actor = ConfigurableActor(n_states, n_actions, cfg).to(device)
        self.critic = ConfigurableCritic(n_states, cfg).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.priorities = np.zeros(self.capacity, dtype=np.float32)
        self.per_beta = cfg.per_beta_start
        denom = max(1, cfg.per_convergence_updates)
        self.per_beta_increment = (cfg.per_beta_end - cfg.per_beta_start) / denom
        self.train_updates = 0

    def select_action(
        self,
        state: np.ndarray,
        *,
        deterministic: bool,
        explore: bool,
    ) -> Tuple[int, float]:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.actor.eval()
        with torch.no_grad():
            probs = self.actor(state_t, inject_noise=explore and self.cfg.use_colored_noise)
        if deterministic:
            action = torch.argmax(probs, dim=1)
        else:
            action = Categorical(probs).sample()
        selected_prob = probs.gather(1, action.view(-1, 1)).item()
        return int(action.item()), float(max(selected_prob, 1e-12))

    def _learn_batch(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns: torch.Tensor,
        old_probs: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        if weights is None:
            weights = torch.ones((len(states), 1), dtype=torch.float32, device=self.device)

        values = self.critic(states)
        returns_2d = returns.view(-1, 1)
        advantage = (returns_2d - values).detach()

        self.actor.train()
        new_probs = self.actor(
            states,
            inject_noise=self.cfg.use_colored_noise and self.cfg.noise_during_update,
        ).gather(1, actions)
        ratio = new_probs / torch.clamp(old_probs, min=1e-12)
        surrogate_1 = ratio * advantage
        surrogate_2 = torch.clamp(
            ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps
        ) * advantage
        actor_loss = -torch.min(surrogate_1, surrogate_2).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_optimizer.step()

        value_loss = (((returns_2d - values) ** 2) * weights).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        self.critic_optimizer.step()

        priorities = torch.abs(advantage).detach().cpu().numpy().reshape(-1)
        # PER priorities can occasionally contain NaN/Inf when the value loss is
        # temporarily unstable.  Sanitize them before building a probability
        # distribution so numpy.random.choice always receives valid weights.
        priorities = np.nan_to_num(
            priorities, nan=1e-6, posinf=1e6, neginf=1e6
        )
        priorities = np.maximum(priorities, 1e-6) ** self.cfg.per_alpha
        return priorities.astype(np.float32)

    def update(
        self,
        states: Sequence[np.ndarray],
        actions: Sequence[int],
        returns: Sequence[float],
        old_probs: Sequence[float],
    ) -> None:
        if not actions:
            return
        states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).view(-1, 1)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        old_probs_t = torch.as_tensor(old_probs, dtype=torch.float32, device=self.device).view(-1, 1)

        n = len(actions)
        if len(self.priorities) != n:
            self.priorities = np.zeros(n, dtype=np.float32)

        for _ in range(self.cfg.update_epochs):
            self.train_updates += 1
            sampler = BatchSampler(
                SubsetRandomSampler(range(n)), min(self.batch_size, n), drop_last=False
            )
            for idx_list in sampler:
                idx = np.asarray(idx_list, dtype=np.int64)
                p = self._learn_batch(
                    states_t[idx], actions_t[idx], returns_t[idx], old_probs_t[idx]
                )
                self.priorities[idx] = p

            if self.cfg.use_per:
                for _ in range(self.cfg.per_repeats):
                    # Build the PER probabilities entirely in float64.  The
                    # previous version summed float32 priorities and then divided
                    # float64 values by that rounded total; for long trajectories,
                    # the resulting probabilities could fail NumPy's strict
                    # ``sum(p) == 1`` check.
                    raw_priorities = np.asarray(self.priorities, dtype=np.float64)
                    raw_priorities = np.nan_to_num(
                        raw_priorities, nan=0.0, posinf=0.0, neginf=0.0
                    )
                    raw_priorities = np.maximum(raw_priorities, 0.0)
                    total = float(raw_priorities.sum(dtype=np.float64))
                    if not math.isfinite(total) or total <= 0.0:
                        probs = np.full(n, 1.0 / n, dtype=np.float64)
                    else:
                        probs = raw_priorities / total
                        # Normalize once more in float64 and correct the final
                        # element for any residual floating-point round-off.
                        prob_sum = float(probs.sum(dtype=np.float64))
                        if not math.isfinite(prob_sum) or prob_sum <= 0.0:
                            probs = np.full(n, 1.0 / n, dtype=np.float64)
                        else:
                            probs /= prob_sum
                            residual = 1.0 - float(probs[:-1].sum(dtype=np.float64))
                            if residual < 0.0 or not math.isfinite(residual):
                                probs = np.full(n, 1.0 / n, dtype=np.float64)
                            else:
                                probs[-1] = residual
                    sample_n = min(self.batch_size, n)
                    idx = _safe_weighted_sample(probs, sample_n)
                    weights = (n * probs[idx]) ** (-self.per_beta)
                    weights /= max(float(weights.max()), 1e-12)
                    weights_t = torch.as_tensor(
                        weights, dtype=torch.float32, device=self.device
                    ).view(-1, 1)
                    self._learn_batch(
                        states_t[idx], actions_t[idx], returns_t[idx], old_probs_t[idx], weights_t
                    )
                    self.per_beta = min(
                        self.cfg.per_beta_end, self.per_beta + self.per_beta_increment
                    )

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "per_beta": self.per_beta,
            "train_updates": self.train_updates,
        }

    def load_state_dict(self, payload: Dict[str, object]) -> None:
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        if "actor_optimizer" in payload:
            self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        if "critic_optimizer" in payload:
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.per_beta = float(payload.get("per_beta", self.cfg.per_beta_start))
        self.train_updates = int(payload.get("train_updates", 0))


def build_agents(
    operation_count: int, cfg: MPPPOConfig, device: torch.device
) -> Dict[str, PPOAgent]:
    return {
        "job": PPOAgent(8, 4, operation_count, cfg, device),
        "machine": PPOAgent(8, 5, operation_count, cfg, device),
        "agv": PPOAgent(8, 5, operation_count, cfg, device),
    }


def _rule_maps(sit: Situation):
    job_rules = {
        0: sit.job_rule1,
        1: sit.job_rule2,
        2: sit.job_rule3,
        3: sit.job_rule4,
    }
    machine_rules = {
        0: sit.machine_rule1,
        1: sit.machine_rule2,
        2: sit.machine_rule3,
        3: sit.machine_rule4,
        4: sit.machine_rule5,
    }
    agv_rules = {
        0: sit.agv_rule1,
        1: sit.agv_rule2,
        2: sit.agv_rule3,
        3: sit.agv_rule4,
        4: sit.agv_rule5,
    }
    return job_rules, machine_rules, agv_rules


def run_episode(
    instance: InstanceTuple,
    agents: Dict[str, PPOAgent],
    *,
    training: bool,
    deterministic: bool,
) -> EpisodeResult:
    (
        processing_time,
        arrivals,
        due_dates,
        machine_count,
        operation_counts,
        jobs,
        total_operations,
        job_count,
        transport_matrix,
        job_ddt,
        total_agv,
        _new_insert,
        _arrival_mean,
    ) = clone_instance(instance)

    sit = Situation(
        job_count,
        machine_count,
        total_operations,
        jobs,
        processing_time,
        due_dates,
        arrivals,
        transport_matrix,
        job_ddt,
        total_agv,
    )
    job_rules, machine_rules, agv_rules = _rule_maps(sit)

    obs_job_t = np.zeros(4, dtype=np.float32)
    obs_machine_t = np.zeros(4, dtype=np.float32)
    obs_agv_t = np.zeros(4, dtype=np.float32)
    obs_job = np.concatenate((obs_job_t, np.zeros(4, dtype=np.float32)))
    obs_machine = np.concatenate((obs_machine_t, np.zeros(4, dtype=np.float32)))
    obs_agv = np.concatenate((obs_agv_t, np.zeros(4, dtype=np.float32)))

    job_states: List[np.ndarray] = []
    job_actions: List[int] = []
    job_probs: List[float] = []
    machine_states: List[np.ndarray] = []
    machine_actions: List[int] = []
    machine_probs: List[float] = []
    agv_states: List[np.ndarray] = []
    agv_actions: List[int] = []
    agv_probs: List[float] = []
    rewards: List[float] = []

    total_reward = 0.0
    for _ in range(total_operations):
        a_job, p_job = agents["job"].select_action(
            obs_job, deterministic=deterministic, explore=training
        )
        a_machine, p_machine = agents["machine"].select_action(
            obs_machine, deterministic=deterministic, explore=training
        )
        a_agv, p_agv = agents["agv"].select_action(
            obs_agv, deterministic=deterministic, explore=training
        )

        job_i = job_rules[a_job]()
        machine_i = machine_rules[a_machine](Job_i=job_i)
        # Some AGV rules do not use the job/machine arguments.
        if a_agv in (0, 1):
            agv_i = agv_rules[a_agv](Job_i=job_i, Machine=machine_i)
        else:
            agv_i = agv_rules[a_agv]()

        sit.scheduling(job_i, machine_i, agv_i)
        obs_machine_raw, obs_agv_raw, obs_job_raw = sit.features()

        next_job = np.concatenate((obs_job_raw, obs_job_raw - obs_job_t)).astype(np.float32)
        next_machine = np.concatenate(
            (obs_machine_raw, obs_machine_raw - obs_machine_t)
        ).astype(np.float32)
        next_agv = np.concatenate((obs_agv_raw, obs_agv_raw - obs_agv_t)).astype(np.float32)

        reward = float(sit.reward())
        job_states.append(obs_job.copy())
        job_actions.append(a_job)
        job_probs.append(p_job)
        machine_states.append(obs_machine.copy())
        machine_actions.append(a_machine)
        machine_probs.append(p_machine)
        agv_states.append(obs_agv.copy())
        agv_actions.append(a_agv)
        agv_probs.append(p_agv)
        rewards.append(reward)
        total_reward += reward

        obs_job_t = obs_job_raw
        obs_machine_t = obs_machine_raw
        obs_agv_t = obs_agv_raw
        obs_job = next_job
        obs_machine = next_machine
        obs_agv = next_agv

    total_tardiness = 0.0
    for i, job in enumerate(sit.Jobs):
        completion = max(job.End)
        if completion > due_dates[i]:
            total_tardiness += completion - due_dates[i]
    mean_tardiness = total_tardiness / job_count

    return EpisodeResult(
        mean_tardiness=float(mean_tardiness),
        reward=float(total_reward),
        job_states=job_states,
        job_actions=job_actions,
        job_probs=job_probs,
        machine_states=machine_states,
        machine_actions=machine_actions,
        machine_probs=machine_probs,
        agv_states=agv_states,
        agv_actions=agv_actions,
        agv_probs=agv_probs,
        rewards=rewards,
    )


def discounted_returns(rewards: Sequence[float], gamma: float) -> List[float]:
    result: List[float] = []
    running = 0.0
    for reward in reversed(rewards):
        running = float(reward) + gamma * running
        result.append(running)
    result.reverse()
    return result


def evaluate_agents(
    agents: Dict[str, PPOAgent],
    instances: Sequence[InstanceTuple],
    *,
    repeats: int,
    deterministic: bool,
    seed_base: int,
) -> Dict[str, float]:
    tardiness: List[float] = []
    for instance_id, instance in enumerate(instances):
        for repeat in range(repeats):
            set_global_seed(seed_base + instance_id * 1009 + repeat)
            result = run_episode(
                instance,
                agents,
                training=False,
                deterministic=deterministic,
            )
            tardiness.append(result.mean_tardiness)
    arr = np.asarray(tardiness, dtype=np.float64)
    return {
        "mean_tardiness": float(arr.mean()),
        "std_tardiness": float(arr.std(ddof=1) if len(arr) > 1 else 0.0),
        "median_tardiness": float(np.median(arr)),
        "n_evaluations": int(len(arr)),
    }


def save_checkpoint(
    path: Path,
    agents: Dict[str, PPOAgent],
    cfg: MPPPOConfig,
    env_cfg: EnvironmentConfig,
    seed: int,
    episode: int,
) -> None:
    """Save a checkpoint safely on Windows paths containing Chinese text.

    Some older PyTorch builds cannot open a Unicode path directly and report
    the misleading error "Parent directory ... does not exist". Opening the
    destination with Python first avoids that PyTorch path-handling issue.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(cfg),
        "environment": asdict(env_cfg),
        "seed": seed,
        "episode": episode,
        "agents": {name: agent.state_dict() for name, agent in agents.items()},
    }

    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("wb") as file_obj:
            torch.save(payload, file_obj)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_checkpoint(
    path: Path, operation_count: int, device: torch.device
) -> Tuple[Dict[str, PPOAgent], MPPPOConfig, EnvironmentConfig, int, int]:
    payload = torch.load(path, map_location=device)
    cfg = MPPPOConfig(**payload["config"])
    env_cfg = EnvironmentConfig(**payload["environment"])
    agents = build_agents(operation_count, cfg, device)
    for name, state in payload["agents"].items():
        agents[name].load_state_dict(state)
    return agents, cfg, env_cfg, int(payload["seed"]), int(payload["episode"])


def train_one_run(
    cfg: MPPPOConfig,
    env_cfg: EnvironmentConfig,
    *,
    seed: int,
    output_dir: Path,
    validation_instances: Optional[Sequence[InstanceTuple]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_global_seed(seed)
    train_instance = make_instance(env_cfg, seed)
    operation_count = int(train_instance[6])
    agents = build_agents(operation_count, cfg, device)

    if validation_instances is None:
        validation_instances = [
            make_instance(env_cfg, 100_000 + i)
            for i in range(cfg.validation_instances)
        ]

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "mpppo": asdict(cfg),
                "environment": asdict(env_cfg),
                "seed": seed,
                "device": str(device),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    train_rows: List[Dict[str, float]] = []
    val_rows: List[Dict[str, float]] = []
    best_val = float("inf")
    best_episode = 0
    start_time = time.time()
    episodes_done = 0
    next_eval = cfg.eval_interval

    while episodes_done < cfg.max_episodes:
        batch_episode_count = min(
            cfg.memory_episodes, cfg.max_episodes - episodes_done
        )
        aggregate = {
            "job_states": [], "job_actions": [], "job_probs": [],
            "machine_states": [], "machine_actions": [], "machine_probs": [],
            "agv_states": [], "agv_actions": [], "agv_probs": [],
            "returns": [],
        }

        for local_episode in range(batch_episode_count):
            episode_seed = seed * 1_000_003 + episodes_done + local_episode
            set_global_seed(episode_seed)
            if cfg.regenerate_train_instance_each_episode:
                current_instance = make_instance(env_cfg, episode_seed)
            else:
                current_instance = train_instance

            result = run_episode(
                current_instance,
                agents,
                training=True,
                deterministic=False,
            )
            returns = discounted_returns(result.rewards, cfg.gamma)
            aggregate["job_states"].extend(result.job_states)
            aggregate["job_actions"].extend(result.job_actions)
            aggregate["job_probs"].extend(result.job_probs)
            aggregate["machine_states"].extend(result.machine_states)
            aggregate["machine_actions"].extend(result.machine_actions)
            aggregate["machine_probs"].extend(result.machine_probs)
            aggregate["agv_states"].extend(result.agv_states)
            aggregate["agv_actions"].extend(result.agv_actions)
            aggregate["agv_probs"].extend(result.agv_probs)
            aggregate["returns"].extend(returns)

            train_rows.append(
                {
                    "episode": episodes_done + local_episode + 1,
                    "mean_tardiness": result.mean_tardiness,
                    "reward": result.reward,
                }
            )

        agents["job"].update(
            aggregate["job_states"], aggregate["job_actions"],
            aggregate["returns"], aggregate["job_probs"]
        )
        agents["machine"].update(
            aggregate["machine_states"], aggregate["machine_actions"],
            aggregate["returns"], aggregate["machine_probs"]
        )
        agents["agv"].update(
            aggregate["agv_states"], aggregate["agv_actions"],
            aggregate["returns"], aggregate["agv_probs"]
        )
        episodes_done += batch_episode_count

        if episodes_done >= next_eval or episodes_done == cfg.max_episodes:
            metrics = evaluate_agents(
                agents,
                validation_instances,
                repeats=cfg.eval_repeats,
                deterministic=cfg.deterministic_eval,
                seed_base=seed + 500_000,
            )
            row = {"episode": episodes_done, **metrics}
            val_rows.append(row)
            pd.DataFrame(train_rows).to_csv(output_dir / "train_history.csv", index=False)
            pd.DataFrame(val_rows).to_csv(output_dir / "validation_history.csv", index=False)

            if metrics["mean_tardiness"] < best_val:
                best_val = metrics["mean_tardiness"]
                best_episode = episodes_done
                save_checkpoint(
                    output_dir / "best_model.pt",
                    agents,
                    cfg,
                    env_cfg,
                    seed,
                    episodes_done,
                )
            save_checkpoint(
                output_dir / "last_model.pt",
                agents,
                cfg,
                env_cfg,
                seed,
                episodes_done,
            )
            next_eval += cfg.eval_interval

    elapsed = time.time() - start_time
    val_df = pd.DataFrame(val_rows)
    if val_df.empty:
        final_mean = float("nan")
        final_std = float("nan")
    else:
        final_mean = float(val_df.iloc[-1]["mean_tardiness"])
        final_std = float(val_df.iloc[-1]["std_tardiness"])

    summary: Dict[str, object] = {
        "seed": seed,
        "best_validation_mean_tardiness": float(best_val),
        "best_episode": int(best_episode),
        "final_validation_mean_tardiness": final_mean,
        "final_validation_std_tardiness": final_std,
        "training_seconds": float(elapsed),
        "episodes": int(cfg.max_episodes),
        "config": asdict(cfg),
        "environment": asdict(env_cfg),
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary

# ============================================================================
# Single-file runner for the three required parameter-sensitivity experiments
# ============================================================================
import argparse as _argparse
import hashlib as _hashlib
from dataclasses import replace as _replace

import matplotlib.pyplot as _plt

# Only these three groups are retained to minimize computation.
_REQUIRED_SWEEPS = {
    "beta": [0.0, 0.5, 1.0],
    "clip": [0.1, 0.2, 0.3],
    "lr": [
        (3e-4, 1e-3, "3e-4 / 1e-3"),
        (1e-3, 3e-3, "1e-3 / 3e-3"),
        (3e-3, 1e-2, "3e-3 / 1e-2"),
    ],
}

_BASE_CONFIG = MPPPOConfig(
    hidden_dim=100,
    actor_lr=1e-3,
    critic_lr=3e-3,
    gamma=0.999,
    clip_eps=0.2,
    update_epochs=10,
    max_grad_norm=0.5,
    memory_episodes=9,
    use_resblock=True,
    use_colored_noise=True,
    noise_beta=0.5,
    use_per=True,
    max_episodes=1000,
    eval_interval=250,
    validation_instances=10,
    eval_repeats=1,
    deterministic_eval=True,
)

_ENV_CONFIG = EnvironmentConfig(
    machines=10,
    agvs=5,
    new_jobs=20,
    arrival_mean=50.0,
)

_FORMAL_SEEDS = [3407, 3408, 3409]


def _cfg_hash(cfg: MPPPOConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True)
    return _hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _build_settings(base: MPPPOConfig, selected: Sequence[str]):
    groups = {}
    chosen = set(selected) if selected else {"beta", "clip", "lr"}
    if "beta" in chosen:
        groups["noise_beta"] = [
            (str(v), i, _replace(base, noise_beta=float(v)))
            for i, v in enumerate(_REQUIRED_SWEEPS["beta"])
        ]
    if "clip" in chosen:
        groups["clip_eps"] = [
            (str(v), i, _replace(base, clip_eps=float(v)))
            for i, v in enumerate(_REQUIRED_SWEEPS["clip"])
        ]
    if "lr" in chosen:
        groups["learning_rate_pair"] = [
            (label, i, _replace(base, actor_lr=a_lr, critic_lr=c_lr))
            for i, (a_lr, c_lr, label) in enumerate(_REQUIRED_SWEEPS["lr"])
        ]
    return groups


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def _ci95(std: float, n: int) -> float:
    return 1.96 * std / math.sqrt(n) if n > 1 else 0.0


def _aggregate_and_plot(results_dir: Path) -> None:
    runs_path = results_dir / "all_runs.csv"
    if not runs_path.exists():
        raise FileNotFoundError(f"Missing result file: {runs_path}")

    runs = pd.read_csv(runs_path)
    rows = []
    keys = ["parameter", "value", "candidate_order", "config_hash"]
    for key, group in runs.groupby(keys, dropna=False):
        parameter, value, order, config_hash = key
        best = group["best_validation_mean_tardiness"].astype(float)
        std = best.std(ddof=1) if len(best) > 1 else 0.0
        rows.append({
            "parameter": parameter,
            "value": value,
            "candidate_order": int(order),
            "config_hash": config_hash,
            "n_seeds": len(group),
            "mean_tardiness": best.mean(),
            "std_tardiness": std,
            "ci95": _ci95(std, len(group)),
            "best_episode_mean": group["best_episode"].astype(float).mean(),
            "training_seconds_mean": group["training_seconds"].astype(float).mean(),
        })

    summary = pd.DataFrame(rows).sort_values(["parameter", "candidate_order"])
    analysis_dir = results_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(analysis_dir / "parameter_summary.csv", index=False)
    best_rows = summary.loc[summary.groupby("parameter")["mean_tardiness"].idxmin()]
    best_rows.to_csv(analysis_dir / "recommended_values.csv", index=False)

    display = {
        "noise_beta": r"Colored-noise exponent $\beta$",
        "clip_eps": r"PPO clipping ratio $\epsilon$",
        "learning_rate_pair": "Actor/Critic learning rates",
    }
    for parameter, group in summary.groupby("parameter"):
        group = group.sort_values("candidate_order")
        x = np.arange(len(group))
        fig, ax = _plt.subplots(figsize=(7.0, 4.6))
        ax.errorbar(
            x,
            group["mean_tardiness"],
            yerr=group["std_tardiness"],
            marker="o",
            capsize=4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(group["value"].astype(str))
        ax.set_xlabel(display.get(parameter, parameter))
        ax.set_ylabel("Best validation mean tardiness")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(analysis_dir / f"sensitivity_{parameter}.png", dpi=300)
        fig.savefig(analysis_dir / f"sensitivity_{parameter}.pdf")
        _plt.close(fig)

    print("\nParameter summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved tables and figures to: {analysis_dir}")


def _run_required_experiments(args) -> None:
    base = _BASE_CONFIG
    env = _ENV_CONFIG
    seeds = list(_FORMAL_SEEDS)

    if args.mode == "quick":
        base = _replace(
            base,
            max_episodes=600,
            validation_instances=5,
            eval_repeats=1,
            eval_interval=100,
        )
        seeds = [3407]
    elif args.mode == "smoke":
        base = _replace(
            base,
            max_episodes=2,
            validation_instances=1,
            eval_repeats=1,
            eval_interval=1,
            memory_episodes=1,
            update_epochs=1,
            use_per=False,
        )
        env = EnvironmentConfig(machines=5, agvs=3, new_jobs=2, arrival_mean=50.0)
        seeds = [3407]
        args.only = ["beta"]

    groups = _build_settings(base, args.only)
    unique = {}
    for settings in groups.values():
        for _, _, cfg in settings:
            unique.setdefault(_cfg_hash(cfg), cfg)

    results_dir = Path(args.output).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    validation_instances = [
        make_instance(env, 100000 + i) for i in range(base.validation_instances)
    ]

    summaries = {}
    for cfg_hash, cfg in unique.items():
        for seed in seeds:
            run_dir = results_dir / "runs" / f"cfg_{cfg_hash}" / f"seed_{seed}"
            summary_file = run_dir / "summary.json"
            if summary_file.exists() and not args.overwrite:
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
                print(f"[SKIP] cfg={cfg_hash}, seed={seed}")
            else:
                print(f"[RUN ] cfg={cfg_hash}, seed={seed}, device={device}")
                summary = train_one_run(
                    cfg,
                    env,
                    seed=seed,
                    output_dir=run_dir,
                    validation_instances=validation_instances,
                    device=device,
                )
            summaries[(cfg_hash, seed)] = summary

    rows = []
    for parameter, settings in groups.items():
        for label, order, cfg in settings:
            cfg_hash = _cfg_hash(cfg)
            for seed in seeds:
                summary = summaries[(cfg_hash, seed)]
                rows.append({
                    "parameter": parameter,
                    "value": label,
                    "candidate_order": order,
                    "config_hash": cfg_hash,
                    "seed": seed,
                    "best_validation_mean_tardiness": summary["best_validation_mean_tardiness"],
                    "best_episode": summary["best_episode"],
                    "final_validation_mean_tardiness": summary["final_validation_mean_tardiness"],
                    "training_seconds": summary["training_seconds"],
                    "output_dir": summary["output_dir"],
                })

    new_runs = pd.DataFrame(rows)
    runs_path = results_dir / "all_runs.csv"

    # 保留之前已经完成的 beta 结果，并合并本次 clip 和 lr 结果
    if runs_path.exists():
        old_runs = pd.read_csv(runs_path)
        all_runs = pd.concat([old_runs, new_runs], ignore_index=True)

        # 防止重复运行后产生重复记录
        all_runs = all_runs.drop_duplicates(
            subset=["parameter", "value", "seed"],
            keep="last",
        )
    else:
        all_runs = new_runs

    all_runs.to_csv(runs_path, index=False)
    (results_dir / "experiment_metadata.json").write_text(
        json.dumps({
            "mode": args.mode,
            "environment": asdict(env),
            "base_config": asdict(base),
            "seeds": seeds,
            "groups": list(groups),
            "unique_configurations": len(unique),
            "total_training_runs": len(unique) * len(seeds),
            "device": str(device),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _aggregate_and_plot(results_dir)


def _single_file_main() -> None:
    print(f"[SCRIPT VERSION] {SCRIPT_VERSION}")
    parser = _argparse.ArgumentParser(
        description="Run the three required parameter-sensitivity studies in one file."
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "quick", "formal", "analyze"],
        default="formal",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=["beta", "clip", "lr"],
        default=["clip", "lr"],
        help="Omit to run all three required groups.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "required_parameter_results"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "analyze":
        _aggregate_and_plot(Path(args.output).resolve())
    else:
        _run_required_experiments(args)


if __name__ == "__main__":
    _single_file_main()
