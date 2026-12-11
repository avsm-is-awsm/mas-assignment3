"""LBF environment wrapper built on ir-sim.

Ownership split (see the team table):
  - task1 (this file): map, ir-sim world, robots, physics, spawning, food bookkeeping,
    rendering, metrics.
  - task2 (`task2_lbf_rules`): level sampling, cooperative loading, rewards, observations.
    This env only gathers raw state and calls those functions.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import irsim
import numpy as np
import yaml
from irsim.config.path_param import path_manager as irsim_paths
from PIL import Image

from contract.types import (
    ACTION_DELTAS,
    Action,
    EpisodeMetrics,
    LBFConfig,
    MapSpec,
    StepObservation,
    StepOutput,
    load_config,
)
from task1_map_env.map_loader import load_occupancy_map, sample_free_positions
from task2_lbf_rules.lbf_rules import (
    assign_levels,
    compute_step_rewards,
    resolve_cooperative_loads,
)
from task2_lbf_rules.observations import build_step_observation


# unit direction per action, indexed by int(Action)
_ACTION_DIRS = np.array([ACTION_DELTAS[a] for a in sorted(Action)], dtype=np.float32)


class LBFIRSimEnv:
    """Level-Based Foraging environment wrapping `irsim.EnvBase`."""

    def __init__(
        self,
        cfg: LBFConfig | None = None,
        n_agents: int | None = None,
        headless: bool = True,
        save_ani: bool = False,
        seed: int = 0,
    ) -> None:

        self.project_root_path = Path(__file__).parents[1]
        self.config_dir = self.project_root_path / "configs"
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.cfg: LBFConfig = cfg if cfg is not None else load_config(self.config_dir / "default.yaml")
        self.n_agents = int(n_agents if n_agents is not None else self.cfg.lbf["n_agents"])
        self.headless = headless
        self.save_ani = save_ani
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.max_steps = int(self.cfg.world["max_steps"])

        # the map is static for the lifetime of the env: load it and write the PNG once
        self.map_spec: MapSpec = self._load_MapSpec()
        self._run_tag = f"{id(self):x}"                                  # unique per instance
        self.obstacle_png = (self.config_dir / f"obstacles_{self._run_tag}.png").resolve()
        self.world_yaml = (self.config_dir / f"world_{self._run_tag}.yaml").resolve()
        self._save_obstacle_png(self.map_spec, self.obstacle_png)
        self._create_irsim_world_yaml()

        # simulator
        self.env: Any | None = None                 # irsim.EnvBase
        self.robots: list[Any] = []                 # irsim robot objects, fixed agent order
        self.robot_names: list[str] = []

        # LBF state (plain arrays, the format task2 expects)
        self.robot_levels = np.zeros(0, dtype=np.int64)          # (N,)
        self.food_positions = np.zeros((0, 2), dtype=np.float32)  # (F, 2)
        self.food_levels = np.zeros(0, dtype=np.int64)            # (F,)
        self.food_active = np.zeros(0, dtype=bool)                # (F,) False once collected

        # per-step state
        self.step_count = 0
        self._prev_actions = np.zeros(0, dtype=np.int64)          # (N,) actions of last step
        self._last_collided = np.zeros(0, dtype=bool)             # (N,) collided during last step
        self._prev_food_dist: np.ndarray | None = None            # (N,) for distance shaping

        # episode metrics
        self._reset_metrics()

    # ------------------------------------------------------------------ #
    #  PUBLIC API
    # ------------------------------------------------------------------ #

    def reset(
        self,
        seed: int | None = None,
        n_agents: int | None = None,
    ) -> StepObservation:
        """Reset arena, respawn robots and food items, and return initial observation."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        n_agents = int(n_agents if n_agents is not None else self.n_agents)

        # rebuild the ir-sim world only when the number of robots changes
        if self.env is None or n_agents != len(self.robots):
            self.n_agents = n_agents
            self._create_world()

        # task2: agent and food levels
        n_foods = int(self.cfg.lbf["n_foods"])
        agent_levels, food_levels = assign_levels(self.n_agents, n_foods, self.cfg, self.rng)
        self.robot_levels = np.asarray(agent_levels, dtype=np.int64)
        self.food_levels = np.asarray(food_levels, dtype=np.int64)

        self._place_objects(self.n_agents, n_foods, self.rng)
        self.env.refresh()                          # sync lidar/collision after teleporting

        self.step_count = 0
        self._prev_actions = np.full(self.n_agents, int(Action.STAY), dtype=np.int64)
        self._last_collided = np.zeros(self.n_agents, dtype=bool)
        self._prev_food_dist = self._nearest_food_dist(self._positions())
        self._reset_metrics()

        return self._build_observation()

    def step(self, actions: np.ndarray | Sequence[int | Action]) -> StepOutput:
        """Run `world.substeps` physics ticks, resolve LOAD actions, and return StepOutput."""
        assert self.env is not None, "call reset() first"

        acts = np.asarray([int(a) for a in actions], dtype=np.int64)
        if acts.shape != (self.n_agents,):
            raise ValueError(f"Expected {self.n_agents} actions, got shape {acts.shape}")
        if acts.min() < 0 or acts.max() >= len(_ACTION_DIRS):
            raise ValueError(f"Actions must be in [0, {len(_ACTION_DIRS) - 1}], got {acts}")

        # ---- physics: hold the velocity command for `substeps` ticks ----
        speed = float(self.cfg.robot["max_speed"])
        vels = _ACTION_DIRS[acts] * speed
        action_dict = {name: [float(v[0]), float(v[1])]
                       for name, v in zip(self.robot_names, vels)}

        collided = np.zeros(self.n_agents, dtype=bool)
        for _ in range(int(self.cfg.world["substeps"])):
            self.env.step(action_dict)
            collided |= self._collision_flags()     # in "stop" mode a collided robot stays frozen

        # a frozen robot keeps its collision flag, so only count/penalize the step it crashed
        new_collisions = collided & ~self._last_collided

        pos = self._positions()

        # ---- task2: cooperative loading ----
        collected, coop_rewards, failed_load_mask = resolve_cooperative_loads(
            agent_positions=pos,
            agent_levels=self.robot_levels,
            actions=acts,
            food_positions=self.food_positions,
            food_levels=self.food_levels,
            food_active=self.food_active.copy(),    # task2 must not mutate env state
            pickup_radius=float(self.cfg.robot["pickup_radius"]),
        )
        coop_rewards = np.asarray(coop_rewards, dtype=np.float32)
        failed_load_mask = np.asarray(failed_load_mask, dtype=bool)
        collected = [int(j) for j in collected]

        # count cooperative pickups before the foods disappear
        self._n_coop_collected += sum(self._n_loaders(j, pos, acts) >= 2 for j in collected)
        self._delete_objects(collected)

        # ---- task2: rewards ----
        curr_food_dist = self._nearest_food_dist(pos)
        rewards = np.asarray(compute_step_rewards(
            coop_rewards=coop_rewards,
            failed_load_mask=failed_load_mask,
            collisions=new_collisions,
            prev_nearest_food_dist=self._prev_food_dist,
            curr_nearest_food_dist=curr_food_dist,
            cfg=self.cfg,
        ), dtype=np.float32)

        # ---- bookkeeping ----
        self.step_count += 1
        self._prev_actions = acts
        self._last_collided = collided
        self._prev_food_dist = curr_food_dist

        self._coop_return += float(coop_rewards.sum())
        self._n_collected += len(collected)
        self._collisions += int(new_collisions.sum())
        self._failed_loads += int(failed_load_mask.sum())

        all_collected = not self.food_active.any()
        if all_collected and self._makespan is None:
            self._makespan = self.step_count
        terminated = bool(all_collected)
        truncated = bool(not terminated and self.step_count >= self.max_steps)

        next_obs = self._build_observation()
        info = {
            "step": self.step_count,
            "foods_remaining": int(self.food_active.sum()),
            "collected": collected,
            "collisions": new_collisions.copy(),
            "frozen": collided.copy(),               # True while stopped after a collision
            "failed_loads": failed_load_mask.copy(),
            "coop_rewards": coop_rewards,
        }

        return StepOutput(
            next_obs=next_obs,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def render(self, attention_weights: np.ndarray | None = None) -> None:
        """Render current frame and optionally overlay GNN communication edges.

        :param attention_weights: optional (N, N) weights; edges with weight < 0.1 are hidden
        """
        if self.env is None or (self.headless and not self.save_ani):
            return

        self.env.render()

        # uneaten food (drawn fresh every frame, cleared on the next render)
        if self.food_active.any():
            pts = [p.reshape(2, 1) for p in self.food_positions[self.food_active]]
            self.env.draw_points(pts, s=60, c="tab:orange", refresh=True)

        # communication edges within comm_radius
        pos = self._positions()
        comm_r = float(self.cfg.robot["comm_radius"])
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if np.linalg.norm(pos[i] - pos[j]) > comm_r:
                    continue
                if attention_weights is not None:
                    if max(attention_weights[i, j], attention_weights[j, i]) < 0.1:
                        continue
                traj = [pos[i].reshape(2, 1), pos[j].reshape(2, 1)]
                self.env.draw_trajectory(traj, traj_type="-r", refresh=True)

    def get_metrics(self) -> EpisodeMetrics:
        """Return summary metrics for the episode."""
        n_foods = max(len(self.food_levels), 1)
        return EpisodeMetrics(
            normalized_return=float(self._coop_return),          # sum of task2 coop rewards
            collection_rate=self._n_collected / n_foods,
            coop_collection_rate=self._n_coop_collected / max(self._n_collected, 1),
            makespan=int(self._makespan if self._makespan is not None else self.max_steps),
            collisions=int(self._collisions),
            failed_loads=int(self._failed_loads),
            mean_degree=self._degree_sum / max(self._degree_count, 1),
        )

    def close(self, save_gif_path: str | None = None) -> None:
        """Close the simulator and optionally export GIF animation."""
        if self.env is not None:
            ani_name = f"lbf_{self._run_tag}"
            self.env.end(ending_time=0.0, ani_name=ani_name)
            self.env = None

            if self.save_ani and save_gif_path is not None:
                gif = Path(irsim_paths.ani_path) / f"{ani_name}.gif"
                if gif.exists():
                    Path(save_gif_path).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(gif), save_gif_path)

        for tmp in (self.world_yaml, self.obstacle_png):
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    #  CREATE MAP / WORLD
    # ------------------------------------------------------------------ #

    def _load_MapSpec(self) -> MapSpec:
        return load_occupancy_map(
            map_name=self.cfg.world["map_name"],
            world_width=float(self.cfg.world["width"]),
            world_height=float(self.cfg.world["height"]),
            mdownsample=int(self.cfg.world["mdownsample"]),
            robot_radius=float(self.cfg.robot["radius"]),
            safety_margin=float(self.cfg.robot["safety_margin"]),
        )

    @staticmethod
    def _save_obstacle_png(spec: MapSpec, path: Path) -> None:
        """Write the occupancy grid so ir-sim's image loader reads it back exactly."""
        gray = 1.0 - np.clip(spec.grid_map, 0, 100) / 100.0     # 100 -> black, 0 -> white
        img = np.flipud(gray.T)                                  # row 0 = top = max y
        Image.fromarray((img * 255).round().astype(np.uint8), mode="L").save(path)

    def _create_irsim_world_yaml(self) -> None:
        """ir-sim rejects most experiment keys: write only valid world keys."""
        w = self.cfg.world
        spec = self.map_spec
        irsim_world = {
            "world": {
                "width": float(spec.width),
                "height": float(spec.height),
                "offset": [float(v) for v in spec.offset],
                "step_time": float(w["step_time"]),
                "collision_mode": str(w["collision_mode"]),
                "obstacle_map": str(self.obstacle_png),          # absolute path
                "mdownsample": 5,                                # map_loader already downsampled
            }
        }
        with open(self.world_yaml, "w") as file:
            yaml.safe_dump(irsim_world, file, sort_keys=False)

    def _create_world(self) -> None:
        """Create the ir-sim world and the robots (positions are set in _place_objects)."""
        if self.env is not None:
            self.env.end(ending_time=0.0)

        make_kwargs: dict[str, Any] = {"save_ani": self.save_ani, "log_level": "WARNING"}
        if self.save_ani:
            make_kwargs["display"] = False          # offscreen rendering, still saves frames
        else:
            make_kwargs["headless"] = self.headless

        self.env = irsim.make(str(self.world_yaml), **make_kwargs)

        robot_cfg = self.cfg.robot
        r = float(robot_cfg["radius"])
        self.robot_names = [f"robot_{i}" for i in range(self.n_agents)]
        self.robots = [
            self.env.create_robot(
                name=name,
                kinematics={"name": robot_cfg["kinematics"]},
                shape={"name": "circle", "radius": r},
                state=[0.0, 0.0, 0.0],                           # placeholder, moved in reset
                vel_min=[-float(robot_cfg["max_speed"]), -float(robot_cfg["max_speed"])],
                vel_max=[float(robot_cfg["max_speed"]), float(robot_cfg["max_speed"])],
                sensors=[{"type": "lidar2d", "number": int(robot_cfg["lidar_beams"]),
                          "range_max": float(robot_cfg["obs_radius"]), "angle_range": 6.2832}],
            )
            for name in self.robot_names
        ]
        self.env.add_objects(self.robots)

    def _place_objects(self, n_agents: int, n_foods: int, rng: np.random.Generator) -> None:
        """Teleport robots to fresh spawns and place a new set of foods."""
        assert self.env is not None

        start_pos = np.asarray(sample_free_positions(
            map_spec=self.map_spec,
            num_positions=n_agents + n_foods,
            min_separation=float(self.cfg.lbf["min_spawn_separation"]),  # >= 2*(radius+margin)
            rng=rng,
            max_attempts=5000,
        ), dtype=np.float32)

        for robot, (x, y) in zip(self.robots, start_pos[:n_agents]):
            robot.set_state([float(x), float(y), 0.0], init=True)
            robot.reset()          # clears collision/stop flags and trajectory from last episode

        self.food_positions = start_pos[n_agents:].copy()
        self.food_active = np.ones(n_foods, dtype=bool)

    def _delete_objects(self, collected: list[int]) -> None:
        """Remove collected foods (they are plain data, so just deactivate them)."""
        if collected:
            self.food_active[np.asarray(collected, dtype=np.int64)] = False

    # ------------------------------------------------------------------ #
    #  STEP HELPERS
    # ------------------------------------------------------------------ #

    def _reset_metrics(self) -> None:
        self._coop_return = 0.0
        self._n_collected = 0
        self._n_coop_collected = 0
        self._makespan: int | None = None
        self._collisions = 0
        self._failed_loads = 0
        self._degree_sum = 0.0
        self._degree_count = 0

    def _positions(self) -> np.ndarray:
        """(N, 2) robot positions in the fixed agent order."""
        return np.array([rb.state[:2, 0] for rb in self.robots], dtype=np.float32).reshape(-1, 2)

    def _velocities(self) -> np.ndarray:
        """(N, 2) robot velocities (omni: vx, vy)."""
        return np.array([rb.velocity[:2, 0] for rb in self.robots], dtype=np.float32).reshape(-1, 2)

    def _lidar_scans(self) -> np.ndarray:
        """(N, lidar_beams) ranges; misses report range_max (= obs_radius)."""
        return np.array([rb.get_lidar_scan()["ranges"] for rb in self.robots], dtype=np.float32)

    def _collision_flags(self) -> np.ndarray:
        """(N,) bool, robots currently in collision."""
        return np.array([bool(rb.collision) for rb in self.robots], dtype=bool)

    def _nearest_food_dist(self, pos: np.ndarray) -> np.ndarray:
        """(N,) distance from each agent to its nearest active food (0 if none left)."""
        if not self.food_active.any():
            return np.zeros(len(pos), dtype=np.float32)
        food = self.food_positions[self.food_active]
        return np.linalg.norm(pos[:, None, :] - food[None, :, :], axis=-1).min(axis=1)

    def _n_loaders(self, food_idx: int, pos: np.ndarray, acts: np.ndarray) -> int:
        """Number of agents that chose LOAD within pickup_radius of a food."""
        d = np.linalg.norm(pos - self.food_positions[food_idx], axis=1)
        return int(((acts == int(Action.LOAD)) & (d <= float(self.cfg.robot["pickup_radius"]))).sum())

    def _build_observation(self) -> StepObservation:
        """Gather raw simulator state and hand it to task2's observation builder."""
        obs = build_step_observation(
            agent_positions=self._positions(),
            agent_velocities=self._velocities(),
            agent_levels=self.robot_levels,
            agent_collisions=self._last_collided,
            lidar_scans=self._lidar_scans(),
            prev_actions=self._prev_actions,
            food_positions=self.food_positions,
            food_levels=self.food_levels,
            food_active=self.food_active.copy(),
            step_count=self.step_count,
            cfg=self.cfg,
        )
        obs.validate(expected_n=self.n_agents)

        # metric: mean number of neighbours (excluding self)
        self._degree_sum += float((obs.adj.sum() - self.n_agents) / max(self.n_agents, 1))
        self._degree_count += 1
        return obs


if __name__ == "__main__":
    test_env = LBFIRSimEnv(headless=False)
    first = test_env.reset(seed=0)
    print("obs", first.obs.shape, "idqn_obs", first.idqn_obs.shape,
          "adj", first.adj.shape, "edge_feats", first.edge_feats.shape)

    rng = np.random.default_rng(0)
    for _ in range(50):
        out = test_env.step(rng.integers(0, len(Action), size=test_env.n_agents))
        test_env.render()
        if out.terminated or out.truncated:
            break

    print(test_env.get_metrics())
    test_env.close()