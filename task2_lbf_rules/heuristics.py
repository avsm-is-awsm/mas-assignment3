"""Decentralized rule-based GreedyCoop baseline using only local StepObservation."""

from __future__ import annotations

import numpy as np

from contract.types import (
    ACTION_DELTAS,
    Action,
    FOOD_SLOT_DIM,
    LBFConfig,
    SELF_FEAT_DIM,
    StepObservation,
)

_CARDINAL_ACTIONS = (Action.NORTH, Action.SOUTH, Action.EAST, Action.WEST)
_CARDINAL_DIRS = np.array([ACTION_DELTAS[a] for a in _CARDINAL_ACTIONS], dtype=np.float32)
_CARDINAL_ANGLES = np.arctan2(_CARDINAL_DIRS[:, 1], _CARDINAL_DIRS[:, 0])


def _angle_diff(angles: np.ndarray, target: float) -> np.ndarray:
    """Smallest signed angular distance in [-pi, pi]."""
    return (angles - target + np.pi) % (2.0 * np.pi) - np.pi


class GreedyCoopPolicy:
    """Heuristic POSG baseline navigating to feasible visible foods with LiDAR avoidance."""

    def __init__(self, cfg: LBFConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._explore_dirs = np.zeros((0, 2), dtype=np.float32)
        self._wait_steps = np.zeros(0, dtype=np.int32)
        self._prev_pos = np.zeros((0, 2), dtype=np.float32)

    def reset(self) -> None:
        """Clear per-agent exploration memory between episodes."""
        self._explore_dirs = np.zeros((0, 2), dtype=np.float32)
        self._wait_steps = np.zeros(0, dtype=np.int32)
        self._prev_pos = np.zeros((0, 2), dtype=np.float32)

    def _ensure_state(self, n_agents: int) -> None:
        if len(self._explore_dirs) == n_agents:
            return
        angles = self.rng.uniform(-np.pi, np.pi, size=n_agents)
        self._explore_dirs = np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)
        self._wait_steps = np.zeros(n_agents, dtype=np.int32)
        self._prev_pos = np.full((n_agents, 2), np.nan, dtype=np.float32)

    def _rotate_explore_dir(self, agent_idx: int) -> None:
        cur = float(np.arctan2(self._explore_dirs[agent_idx, 1], self._explore_dirs[agent_idx, 0]))
        delta = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(np.pi / 3.0, 2.0 * np.pi / 3.0))
        self._explore_dirs[agent_idx] = [np.cos(cur + delta), np.sin(cur + delta)]

    @staticmethod
    def _pick_cardinal_move(
        goal_vec: np.ndarray,
        lidar_norm: np.ndarray,
        lidar_angles: np.ndarray,
        wall_dists_m: np.ndarray,
        obs_radius: float,
        hard_stop_m: float,
        soft_avoid_m: float,
        safe_wall_m: float,
    ) -> int:
        norm = float(np.linalg.norm(goal_vec))
        desired = goal_vec / norm if norm > 1e-6 else np.zeros(2, dtype=np.float32)

        # Wall ordering in SELF_FEAT_DIM[7:11]: [left, right, bottom, top]
        wall_clear = (
            wall_dists_m[3] > safe_wall_m,  # NORTH (+y)
            wall_dists_m[2] > safe_wall_m,  # SOUTH (-y)
            wall_dists_m[1] > safe_wall_m,  # EAST (+x)
            wall_dists_m[0] > safe_wall_m,  # WEST (-x)
        )

        best_action = int(Action.STAY)
        best_score = -np.inf
        for idx, action in enumerate(_CARDINAL_ACTIONS):
            cone_mask = np.abs(_angle_diff(lidar_angles, float(_CARDINAL_ANGLES[idx]))) <= (np.pi / 4.0)
            min_ray_m = (float(lidar_norm[cone_mask].min()) * obs_radius) if np.any(cone_mask) else obs_radius

            score = float(np.dot(desired, _CARDINAL_DIRS[idx]))
            if not wall_clear[idx] or min_ray_m <= hard_stop_m:
                score -= 6.0
            elif min_ray_m < soft_avoid_m:
                score -= 2.5 * (soft_avoid_m - min_ray_m) / max(soft_avoid_m - hard_stop_m, 1e-6)

            if score > best_score:
                best_score = score
                best_action = int(action)

        return best_action

    def _visible_teammates(
        self,
        agent_idx: int,
        my_level: float,
        step_obs: StepObservation,
        obs_radius: float,
        comm_radius: float,
        max_agent_level: float,
    ) -> list[tuple[np.ndarray, float]]:
        vis: list[tuple[np.ndarray, float]] = []
        n_agents = len(step_obs.obs)
        for u in range(n_agents):
            if u == agent_idx or not step_obs.adj[agent_idx, u]:
                continue
            dist_m = float(step_obs.edge_feats[agent_idx, u, 2]) * comm_radius
            if dist_m <= obs_radius:
                rel_m = step_obs.edge_feats[agent_idx, u, :2] * comm_radius
                lvl_u = my_level + float(step_obs.edge_feats[agent_idx, u, 3]) * max_agent_level
                vis.append((rel_m, lvl_u))
        return vis

    def _decide_agent(
        self,
        agent_idx: int,
        obs_row: np.ndarray,
        lidar_row: np.ndarray,
        food_rows: np.ndarray,
        vis_teammates: list[tuple[np.ndarray, float]],
        lidar_angles: np.ndarray,
        params: dict[str, float],
    ) -> int:
        width = params["width"]
        height = params["height"]
        obs_radius = params["obs_radius"]
        pickup_radius = params["pickup_radius"]
        max_agent_level = params["max_agent_level"]
        max_food_level = params["max_food_level"]

        pos = np.array([obs_row[0] * width, obs_row[1] * height], dtype=np.float32)
        my_level = float(obs_row[4]) * max_agent_level
        collided = bool(obs_row[5] > 0.5)
        wall_dists_m = np.array(
            [obs_row[7] * width, obs_row[8] * width, obs_row[9] * height, obs_row[10] * height],
            dtype=np.float32,
        )

        stuck = collided or (
            np.isfinite(self._prev_pos[agent_idx]).all()
            and float(np.linalg.norm(pos - self._prev_pos[agent_idx])) < 0.05
        )
        self._prev_pos[agent_idx] = pos

        vis_foods = [slot for slot in food_rows if slot[5] > 0.5]
        if not vis_foods:
            self._wait_steps[agent_idx] = 0
            if stuck:
                self._rotate_explore_dir(agent_idx)
            return self._pick_cardinal_move(
                self._explore_dirs[agent_idx],
                lidar_row,
                lidar_angles,
                wall_dists_m,
                obs_radius,
                params["hard_stop_m"],
                params["soft_avoid_m"],
                params["safe_wall_m"],
            )

        vis_power = my_level + sum(lvl for _, lvl in vis_teammates)

        for slot in vis_foods:
            if slot[4] <= 0.5:
                continue
            f_rel = slot[:2] * obs_radius
            f_level = float(slot[3]) * max_food_level
            ally_power = my_level + sum(
                lvl_u
                for rel_u, lvl_u in vis_teammates
                if float(np.linalg.norm(rel_u - f_rel)) <= pickup_radius
            )
            if ally_power + 1e-4 >= f_level:
                self._wait_steps[agent_idx] = 0
                return int(Action.LOAD)
            if vis_power + 1e-4 >= f_level and self._wait_steps[agent_idx] < 10:
                self._wait_steps[agent_idx] += 1
                return int(Action.STAY)

        self._wait_steps[agent_idx] = 0
        solo = [s for s in vis_foods if float(s[3]) * max_food_level <= my_level + 1e-4]
        coop = [s for s in vis_foods if float(s[3]) * max_food_level <= vis_power + 1e-4]
        target = min(solo or coop or vis_foods, key=lambda s: float(s[2]))

        goal_vec = target[:2] * obs_radius
        if stuck:
            perp = np.array([-goal_vec[1], goal_vec[0]], dtype=np.float32)
            goal_vec = goal_vec + 0.8 * float(self.rng.choice([-1.0, 1.0])) * perp

        return self._pick_cardinal_move(
            goal_vec,
            lidar_row,
            lidar_angles,
            wall_dists_m,
            obs_radius,
            params["hard_stop_m"],
            params["soft_avoid_m"],
            params["safe_wall_m"],
        )

    def select_actions(self, step_obs: StepObservation) -> np.ndarray:
        """Select discrete actions `(N,)` using only local observations within `obs_radius`."""
        obs = step_obs.obs
        n_agents = len(obs)
        self._ensure_state(n_agents)

        obs_radius = float(self.cfg.robot["obs_radius"])
        robot_radius = float(self.cfg.robot["radius"])
        step_dist = (
            float(self.cfg.robot["max_speed"])
            * float(self.cfg.world["step_time"])
            * float(self.cfg.world["substeps"])
        )
        lidar_beams = int(self.cfg.robot["lidar_beams"])
        k_foods = int(self.cfg.observation["k_nearest_foods"])

        params = {
            "width": float(self.cfg.world["width"]),
            "height": float(self.cfg.world["height"]),
            "obs_radius": obs_radius,
            "pickup_radius": float(self.cfg.robot["pickup_radius"]),
            "max_agent_level": float(max(int(v) for v in self.cfg.lbf["agent_levels"])),
            "max_food_level": float(max(int(self.cfg.lbf["max_food_level"]), 1)),
            "hard_stop_m": robot_radius + step_dist + 0.05,
            "soft_avoid_m": robot_radius + step_dist + 0.45,
            "safe_wall_m": robot_radius + step_dist + 0.05,
        }
        comm_radius = float(self.cfg.robot["comm_radius"])

        lidar_start = SELF_FEAT_DIM
        food_start = lidar_start + lidar_beams
        lidar_all = obs[:, lidar_start:food_start]
        foods_all = obs[:, food_start:].reshape(n_agents, k_foods, FOOD_SLOT_DIM)
        lidar_angles = np.linspace(-np.pi, np.pi, num=lidar_beams)

        actions = np.zeros(n_agents, dtype=np.int64)
        for i in range(n_agents):
            my_level = float(obs[i, 4]) * params["max_agent_level"]
            vis_teammates = self._visible_teammates(
                i, my_level, step_obs, obs_radius, comm_radius, params["max_agent_level"]
            )
            actions[i] = self._decide_agent(
                i, obs[i], lidar_all[i], foods_all[i], vis_teammates, lidar_angles, params
            )

        return actions
