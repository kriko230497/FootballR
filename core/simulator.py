# core/simulator.py
#
# Simulator that runs robots and a ball on a Pitch.
#
# Changes from obstacle-avoidance version:
#   - Ball object with physics (friction, wall bouncing)
#   - Robot-ball collision (pushing)
#   - Vision inputs (ball distance/angle, goal distance/angle)
#   - Goal detection
#   - Extended metrics for penalty kick fitness

import numpy as np
from numpy import pi, sqrt
from dataclasses import dataclass, field

from core.pitch import Pitch
from core.robot import Robot
from core.ball import Ball
from core.neural_network import NeuralNetworkController


@dataclass
class RobotState:
    """Per-robot metrics collected during simulation."""
    total_distance: float = 0.0
    visited_cells: set = field(default_factory=set)
    wall_distances: list = field(default_factory=list)
    steps_survived: int = 0
    trajectory: list = field(default_factory=list)
    wheel_speeds: list = field(default_factory=list)
    sensor_log: list = field(default_factory=list)

    # Ball-related metrics
    ball_distances: list = field(default_factory=list)
    ball_touches: int = 0
    min_ball_to_goal: float = float('inf')
    initial_ball_to_goal: float = float('inf')
    ball_in_contact: bool = False


class Simulator:

    def __init__(self, config: dict):
        self.config = config
        self.pitch = Pitch(config)

        self.rng = np.random.default_rng()

        # Populated in reset()
        self.robots: list = []
        self.controllers: list = []
        self.robot_teams: list = []
        self.robot_states: list = []
        self.ball: Ball = None

        # Game state
        self.goal_scored = None       # None, 'left', or 'right'
        self.goal_scored_step = None  # step number when goal was scored
        self.ball_out_of_play = False # True if ball left field (open mode)
        self.ball_out_of_play_step = None

        # Ball trajectory (logged each step for visualization)
        self.ball_trajectory: list = []

        self._stride = config['simulation'].get('trajectory_stride', 1)
        self._max_steps = config['simulation']['max_steps']
        self._cell_size = config['simulation'].get('coverage_cell_size', 0.1)
        self._global_step = 0

        # Ball config
        self._ball_enabled = 'ball' in config

        # Physics substeps (precompute)
        ratio = config['simulation']['timestep'] / config['simulation']['physics_timestep']
        self._num_substeps = int(round(ratio))

    # ────────────────────────────────────────────────────────────
    #  Team queries
    # ────────────────────────────────────────────────────────────

    def get_team_robots(self, team: str):
        """Return list of (index, robot) for a given team."""
        return [(i, r) for i, (r, t) in enumerate(zip(self.robots, self.robot_teams))
                if t == team]

    def get_team_states(self, team: str):
        """Return list of (x, y, q) for a given team."""
        return [r.get_state() for r, t in zip(self.robots, self.robot_teams)
                if t == team]

    # ────────────────────────────────────────────────────────────
    #  Setup
    # ────────────────────────────────────────────────────────────

    def reset(self, random_seed: int = 42):
        """Reset simulation: clear robots, spawn from config, place ball with overlap checks."""
        self.rng = np.random.default_rng(random_seed)

        self.robots = []
        self.controllers = []
        self.robot_teams = []
        self.robot_states = []
        self.goal_scored = None
        self.goal_scored_step = None
        self.ball_out_of_play = False
        self.ball_out_of_play_step = None
        self.ball_trajectory = []
        self._global_step = 0

        placed_robot_positions = []

        # Spawn robots from config
        teams_cfg = self.config.get('teams', {})
        for team_name in ['blue', 'yellow']:
            team = teams_cfg.get(team_name, {})
            n = team.get('num_robots', 0)
            if n == 0:
                continue

            placement = team.get('placement', 'random')
            positions = team.get('positions', [])
            sign = -1.0 if team_name == 'blue' else 1.0

            for i in range(n):
                if placement == 'fixed' and i < len(positions):
                    x, y, q = positions[i]

                    if not self._is_robot_spawn_valid(x, y, placed_robot_positions):
                        raise ValueError(
                            f"Invalid fixed robot spawn for {team_name}[{i}] at ({x:.3f}, {y:.3f})"
                        )
                else:
                    x, y, q = self._sample_valid_robot_pose(
                        sign,
                        placed_robot_positions,
                        team_cfg=team,
                    )

                self._add_robot(x, y, q, team=team_name)
                placed_robot_positions.append((x, y))

        # Place ball
        if self._ball_enabled:
            ball_cfg = self.config['ball']
            ball_placement = ball_cfg.get('placement', 'center')

            if ball_placement == 'fixed':
                bx = ball_cfg.get('x', 0.0)
                by = ball_cfg.get('y', 0.0)

                if not self._is_ball_spawn_valid(bx, by, placed_robot_positions):
                    raise ValueError(
                        f"Invalid fixed ball spawn at ({bx:.3f}, {by:.3f})"
                    )

            elif ball_placement == 'random':
                bx, by = self._sample_valid_ball_position(
                    placed_robot_positions,
                    ball_cfg=ball_cfg,
                )

            else:  # 'center'
                bx, by = 0.0, 0.0

                if not self._is_ball_spawn_valid(bx, by, placed_robot_positions):
                    raise ValueError(
                        f"Invalid center ball spawn at ({bx:.3f}, {by:.3f})"
                    )

            self.ball = Ball(bx, by, self.config)

            # Initialize ball-to-goal distances for each robot
            for i, state in enumerate(self.robot_states):
                team = self.robot_teams[i]
                target_goal_x = self.pitch.half_length if team == 'blue' else -self.pitch.half_length

                initial_btg = sqrt(
                    (self.ball.x - target_goal_x) ** 2 + self.ball.y ** 2
                )

                state.initial_ball_to_goal = initial_btg
                state.min_ball_to_goal = initial_btg
        else:
            self.ball = None

    def _add_robot(self, x: float, y: float, q: float, team: str = 'blue'):
        """Add a robot with its controller and fresh metrics state."""
        robot = Robot(x, y, q, self.config, self.pitch, rng=self.rng)
        controller = NeuralNetworkController(self.config)

        self.robots.append(robot)
        self.controllers.append(controller)
        self.robot_teams.append(team)
        self.robot_states.append(RobotState())
    
    @staticmethod
    def _resolve_range(range_cfg, default_min: float, default_max: float, name: str):
        """Parse [min, max] config ranges and fall back to defaults when absent."""
        if range_cfg is None:
            return float(default_min), float(default_max)

        if not isinstance(range_cfg, (list, tuple)) or len(range_cfg) != 2:
            raise ValueError(f"{name} must be a 2-element list like [min, max].")

        lo = float(range_cfg[0])
        hi = float(range_cfg[1])

        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError(f"{name} must contain finite numbers.")
        if lo > hi:
            raise ValueError(f"{name} must satisfy min <= max, got {range_cfg!r}.")

        return lo, hi

    def _has_spawn_clearance(self, x: float, y: float, radius: float) -> bool:
        """
        Check whether a circular body can be placed at (x, y) without crossing
        the pitch outline.

        This uses the full 12-segment pitch geometry regardless of wall_mode.
        Spawn validity should not depend on whether side/endline walls are
        physically solid during the episode.
        """
        if not self.pitch.is_in_field(x, y):
            return False
        return self.pitch.distance_to_boundary(x, y, solid_only=False) >= radius

    def _is_robot_spawn_valid(self, x: float, y: float, other_positions: list) -> bool:
        """
        Check whether a robot centered at (x, y) is valid:
        - fully inside the pitch outline
        - not overlapping any already-placed robot
        """
        robot_radius = self.config['robot']['body_radius']

        if not self._has_spawn_clearance(x, y, robot_radius):
            return False

        min_dist = 2.0 * robot_radius
        min_dist_sq = min_dist * min_dist

        for ox, oy in other_positions:
            dx = x - ox
            dy = y - oy
            if dx * dx + dy * dy < min_dist_sq:
                return False

        return True

    def _is_ball_spawn_valid(self, x: float, y: float, robot_positions: list) -> bool:
        """
        Check whether a ball centered at (x, y) is valid:
        - fully inside the pitch outline
        - not overlapping any robot
        """
        ball_radius = self.config['ball']['radius']
        robot_radius = self.config['robot']['body_radius']

        if not self._has_spawn_clearance(x, y, ball_radius):
            return False

        min_dist = ball_radius + robot_radius
        min_dist_sq = min_dist * min_dist

        for rx, ry in robot_positions:
            dx = x - rx
            dy = y - ry
            if dx * dx + dy * dy < min_dist_sq:
                return False

        return True

    def _sample_valid_robot_pose(self, sign: float, other_positions: list,
                                 team_cfg: dict = None, max_attempts: int = 200):
        """
        Sample a valid random robot pose.

        Defaults preserve the old behavior:
        - blue robots: left half
        - yellow robots: right half
        - heading: [0, 2π)

        Optional config overrides:
          x_range: [xmin, xmax]
          y_range: [ymin, ymax]
          q_range: [qmin, qmax]
        """
        team_cfg = team_cfg or {}
        hl = self.pitch.half_length
        hw = self.pitch.half_width
        robot_radius = self.config['robot']['body_radius']
        margin = robot_radius

        if sign < 0:
            default_x_min, default_x_max = -hl + margin, -margin
        else:
            default_x_min, default_x_max = margin, hl - margin

        x_min, x_max = self._resolve_range(
            team_cfg.get('x_range'),
            default_x_min,
            default_x_max,
            'teams.*.x_range',
        )
        y_min, y_max = self._resolve_range(
            team_cfg.get('y_range'),
            -hw + margin,
            hw - margin,
            'teams.*.y_range',
        )
        q_min, q_max = self._resolve_range(
            team_cfg.get('q_range'),
            0.0,
            2 * pi,
            'teams.*.q_range',
        )

        for _ in range(max_attempts):
            x = self.rng.uniform(x_min, x_max)
            y = self.rng.uniform(y_min, y_max)
            q = self.rng.uniform(q_min, q_max)

            if self._is_robot_spawn_valid(x, y, other_positions):
                return x, y, q

        raise RuntimeError(
            'Failed to sample a valid robot spawn. '
            'Check teams.*.x_range / y_range / q_range and overlap constraints.'
        )

    def _sample_valid_ball_position(self, robot_positions: list,
                                    ball_cfg: dict = None,
                                    max_attempts: int = 200):
        """
        Sample a valid random ball position.

        Optional config overrides:
          x_range: [xmin, xmax]
          y_range: [ymin, ymax]
        """
        ball_cfg = ball_cfg or {}
        hl = self.pitch.half_length
        hw = self.pitch.half_width
        ball_radius = self.config['ball']['radius']
        margin = ball_radius

        x_min, x_max = self._resolve_range(
            ball_cfg.get('x_range'),
            -hl + margin,
            hl - margin,
            'ball.x_range',
        )
        y_min, y_max = self._resolve_range(
            ball_cfg.get('y_range'),
            -hw + margin,
            hw - margin,
            'ball.y_range',
        )

        for _ in range(max_attempts):
            x = self.rng.uniform(x_min, x_max)
            y = self.rng.uniform(y_min, y_max)

            if self._is_ball_spawn_valid(x, y, robot_positions):
                return x, y

        raise RuntimeError(
            'Failed to sample a valid ball spawn. '
            'Check ball.x_range / y_range and overlap constraints.'
        )

    # ────────────────────────────────────────────────────────────
    #  Weight loading
    # ────────────────────────────────────────────────────────────

    def load_weights(self, weights: np.ndarray, robot_index: int = 0):
        """Load weights into a specific robot's controller."""
        self.controllers[robot_index].set_weights(weights)

    def load_all_weights(self, weight_list: list):
        """Load weights for all robots. weight_list[i] -> robot i."""
        for i, w in enumerate(weight_list):
            self.controllers[i].set_weights(w)

    # ────────────────────────────────────────────────────────────
    #  Simulation step
    # ────────────────────────────────────────────────────────────

    def step(self) -> bool:
        """
        Run one simulation step for all robots + ball.
        Returns True if simulation should continue.
        """
        # Stop if goal already scored or ball out of play
        if self.goal_scored is not None:
            return False
        if self.ball_out_of_play:
            return False

        active = []

        # ── 1) Sense / think / prepare once per robot ──────────────────────────
        for i, (robot, controller) in enumerate(zip(self.robots, self.controllers)):
            if not robot.alive:
                continue

            others = [r for j, r in enumerate(self.robots) if j != i]
            state = self.robot_states[i]
            team = self.robot_teams[i]

            # Target goal: blue attacks right (+1.40), yellow attacks left (-1.40)
            target_goal_x = self.pitch.half_length if team == 'blue' else -self.pitch.half_length

            # 1. Sense (IR + vision)
            if self._ball_enabled:
                inputs = robot.get_all_inputs(
                    other_robots=others,
                    ball=self.ball,
                    target_goal_x=target_goal_x
                )
            else:
                inputs = robot.get_sensor_readings(other_robots=others)

            # 2. Think
            left, right = controller.forward(inputs)
            robot.left_wheel = left
            robot.right_wheel = right

            # 3. Prepare actuation for the whole control step
            old_x, old_y = robot.x, robot.y
            left_speed, right_speed, num_substeps = robot.prepare_update()

            active.append({
                'index': i,
                'robot': robot,
                'state': state,
                'team': team,
                'others': others,
                'inputs': inputs,
                'target_goal_x': target_goal_x,
                'old_x': old_x,
                'old_y': old_y,
                'left_speed': left_speed,
                'right_speed': right_speed,
                'num_substeps': num_substeps,
            })

        # No active robots left
        if not active:
            return False

        # All robots should share the same physics substep count
        num_substeps = active[0]['num_substeps']
        for entry in active[1:]:
            if entry['num_substeps'] != num_substeps:
                raise ValueError("All robots must use the same number of physics substeps")

        # ── 2) Global physics loop: move all robots, then ball once per substep ─
        if self._ball_enabled and self.ball is not None:
            ball = self.ball

            for _ in range(num_substeps):
                # Move every robot once
                for entry in active:
                    entry['robot'].substep(entry['left_speed'], entry['right_speed'])

                # Resolve robot-ball contact for every robot
                for entry in active:
                    robot = entry['robot']
                    state = entry['state']

                    touched = ball.handle_robot_collision(
                        robot,
                        entry['left_speed'],
                        entry['right_speed'],
                    )

                    if touched and not state.ball_in_contact:
                        state.ball_touches += 1
                    state.ball_in_contact = touched

                # Enforce field boundary after robot collision.
                # The wall is a hard constraint — robot cannot push ball through it.
                ball.enforce_field_boundary(self.pitch)

                # Advance ball ONCE globally per physics substep
                if ball.vx != 0.0 or ball.vy != 0.0:
                    ball.substep(self.pitch)

            # Final separation guarantee for visualization/logging
            for entry in active:
                ball.handle_robot_collision(
                    entry['robot'],
                    entry['left_speed'],
                    entry['right_speed'],
                )
            ball.enforce_field_boundary(self.pitch)
        else:
            for _ in range(num_substeps):
                for entry in active:
                    entry['robot'].substep(entry['left_speed'], entry['right_speed'])

        # ── 3) Finalize robots, resolve robot collisions, record metrics ────────
        any_alive = False

        for entry in active:
            robot = entry['robot']
            state = entry['state']
            inputs = entry['inputs']
            old_x = entry['old_x']
            old_y = entry['old_y']
            others = entry['others']
            target_goal_x = entry['target_goal_x']

            robot.finalize_update()

            # Walls + robot-robot collisions
            # In 'walled' mode: collide with all boundary segments
            # In 'open' mode: collide with goal segments only (field boundaries are open)
            robot.check_collision(other_robots=others)

            # Record metrics
            dx = robot.x - old_x
            dy = robot.y - old_y
            state.total_distance += sqrt(dx ** 2 + dy ** 2)

            state.visited_cells.add((
                int(robot.x / self._cell_size),
                int(robot.y / self._cell_size),
            ))

            state.wall_distances.append(robot.get_wall_distance())
            state.steps_survived += 1
            state.wheel_speeds.append((robot.left_wheel_actual, robot.right_wheel_actual))
            state.sensor_log.append(inputs[:8] if self._ball_enabled else inputs)

            # Ball-related metrics
            if self._ball_enabled and self.ball is not None:
                ball_dist = robot.get_distance_to(self.ball.x, self.ball.y)
                state.ball_distances.append(ball_dist)

                ball_to_goal = sqrt(
                    (self.ball.x - target_goal_x) ** 2 + self.ball.y ** 2
                )
                if ball_to_goal < state.min_ball_to_goal:
                    state.min_ball_to_goal = ball_to_goal

            if self._global_step % self._stride == 0:
                state.trajectory.append(robot.get_state())

            any_alive = any_alive or robot.alive

        # ── 4) Ball logging + goal check ────────────────────────────────────────
        if self._ball_enabled and self.ball is not None:
            if self._global_step % self._stride == 0:
                self.ball_trajectory.append((self.ball.x, self.ball.y))

            result = self.pitch.is_goal_scored(self.ball.x, self.ball.y, self.ball.radius)
            if result is not None:
                self.goal_scored = result
                self.goal_scored_step = self._global_step

            # Check if ball left the field (open mode only)
            if (self.pitch.wall_mode == 'open' and
                self.goal_scored is None and
                self.pitch.is_ball_out_of_play(self.ball.x, self.ball.y, self.ball.radius)):
                self.ball_out_of_play = True
                self.ball_out_of_play_step = self._global_step

        self._global_step += 1
        return any_alive and (self.goal_scored is None) and (not self.ball_out_of_play)
    # ────────────────────────────────────────────────────────────
    #  Full run
    # ────────────────────────────────────────────────────────────

    def run(self, weights: np.ndarray, random_seed: int = 42) -> dict:
        """Run a complete simulation with one set of weights (robot 0). Returns metrics dict."""
        self.reset(random_seed)
        self.load_weights(weights, robot_index=0)

        for _ in range(self._max_steps):
            if not self.step():
                break

        return self.get_metrics(robot_index=0)

    # ────────────────────────────────────────────────────────────
    #  Metrics
    # ────────────────────────────────────────────────────────────

    def get_metrics(self, robot_index: int = 0) -> dict:
        """Return metrics for a specific robot."""
        state = self.robot_states[robot_index]
        team = self.robot_teams[robot_index]
        wd = state.wall_distances

        target_goal_x = self.pitch.half_length if team == 'blue' else -self.pitch.half_length
        target_goal_side = 'right' if team == 'blue' else 'left'

        metrics = {
            'steps_survived': state.steps_survived,
            'total_distance': state.total_distance,
            'area_coverage': len(state.visited_cells),
            'avg_wall_distance': float(np.mean(wd)) if wd else 0.0,
            'wheel_speeds': state.wheel_speeds,
            'sensor_readings': state.sensor_log,
        }

        # Ball-related metrics
        if self._ball_enabled and self.ball is not None:
            bd = state.ball_distances
            final_ball_to_goal = sqrt(
                (self.ball.x - target_goal_x) ** 2 + self.ball.y ** 2
            )
            metrics.update({
                'ball_touches': state.ball_touches,
                'avg_ball_distance': float(np.mean(bd)) if bd else 0.0,
                'initial_ball_to_goal': state.initial_ball_to_goal,
                'min_ball_to_goal': state.min_ball_to_goal,
                'final_ball_to_goal': final_ball_to_goal,
                'target_goal_side': target_goal_side,
                'goal_scored': self.goal_scored,
                'goal_scored_step': self.goal_scored_step,
                'ball_out_of_play': self.ball_out_of_play,
                'ball_out_of_play_step': self.ball_out_of_play_step,
                'ball_position': (self.ball.x, self.ball.y),
            })

        return metrics

    def get_all_metrics(self) -> list:
        """Return metrics for every robot."""
        return [self.get_metrics(i) for i in range(len(self.robots))]

    def get_trajectory(self, robot_index: int = 0) -> list:
        """Return trajectory for a specific robot."""
        return self.robot_states[robot_index].trajectory

    def get_all_trajectories(self) -> list:
        """Return trajectories for all robots."""
        return [state.trajectory for state in self.robot_states]

    def get_ball_trajectory(self) -> list:
        """Return ball (x, y) at each logged step."""
        return self.ball_trajectory