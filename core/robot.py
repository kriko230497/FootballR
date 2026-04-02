# core/robot.py
#
# Differential-drive robot with IR sensors and vision inputs.
#
# Configurable via config.yaml:
#   - Sensor normalization method (minmax, inverse, linear_inverted)
#   - Vision inputs (ball/goal distance and angle)
#   - Conservative noise models for IR, vision, and motors

import numpy as np
from numpy import sin, cos, sqrt, arctan2
from core.pitch import Pitch


# ────────────────────────────────────────────────────────────
#  Sensor normalization functions
# ────────────────────────────────────────────────────────────

def _normalize_minmax(distances, sensor_min, sensor_max):
    """
    Linear normalization to [0, 1].
    0 = at min_range (closest), 1 = at max_range or beyond (nothing detected).
    """
    clipped = np.clip(distances, sensor_min, sensor_max)
    return (clipped - sensor_min) / (sensor_max - sensor_min)


def _normalize_inverse(distances, sensor_min, sensor_max):
    clipped = np.clip(distances, sensor_min, sensor_max)
    inv = 1.0 / np.maximum(clipped, 1e-6)
    inv_min = 1.0 / sensor_max
    inv_max = 1.0 / sensor_min
    return (inv - inv_min) / (inv_max - inv_min)


def _normalize_linear_inverted(distances, sensor_min, sensor_max):
    clipped = np.clip(distances, sensor_min, sensor_max)
    return 1.0 - (clipped - sensor_min) / (sensor_max - sensor_min)


NORMALIZATIONS = {
    'minmax': _normalize_minmax,               # [0, 1]: 0=close, 1=far
    'inverse': _normalize_inverse,             # [0, 1]: 0=far, 1=close
    'linear_inverted': _normalize_linear_inverted,  # [0, 1]: 0=far, 1=close
}


class Robot:
    """
    Differential-drive robot that lives on a Pitch.
    """

    def __init__(self, x: float, y: float, q: float, config: dict, pitch: Pitch, rng=None):
        # State
        self.x = x
        self.y = y
        self.q = q
        self.left_wheel = 0.0
        self.right_wheel = 0.0
        self.left_wheel_actual = 0.0
        self.right_wheel_actual = 0.0
        self._max_cmd_delta = config['robot'].get('max_wheel_cmd_delta', 1.0)
        self.alive = True

        self._rng = rng if rng is not None else np.random.default_rng()

        # Reference to the pitch (shared, not owned)
        self.pitch = pitch

        # Constants from config
        self._R = config['robot']['wheel_radius']
        self._L = config['robot']['half_wheelbase']
        self._robot_radius = config['robot']['body_radius']
        self._mass = config['robot'].get('mass', 0.566)    # kg (Khepera IV: 566g)
        self._timestep = config['simulation']['timestep']
        self._physics_timestep = config['simulation']['physics_timestep']
        self._sensor_angles = np.array(config['sensors']['angles'], dtype=float)
        self._sensor_max = float(config['sensors']['max_range'])
        self._sensor_min = float(config['sensors']['min_range'])
        self._max_wheel_speed = config['robot'].get('max_wheel_speed', 1.0)

        # Wall collision mode: 'die' (Floreano) or 'push' (VSSS soccer)
        self._wall_collision_mode = config['robot'].get('wall_collision', 'push')

        # Sensor normalization from config
        norm_name = config.get('sensors', {}).get('normalization', 'minmax')
        if norm_name not in NORMALIZATIONS:
            raise ValueError(f"Unknown sensor normalization: {norm_name!r}. "
                             f"Available: {list(NORMALIZATIONS.keys())}")
        self._normalize = NORMALIZATIONS[norm_name]

        # Vision parameters
        self._vision_cfg = config.get('vision', {})
        self._vision_mode = str(self._vision_cfg.get('mode', 'omnidirectional')).lower()
        if self._vision_mode not in {'omnidirectional', 'omni', 'frontal', 'front'}:
            raise ValueError(
                f"Unknown vision.mode: {self._vision_mode!r}. Expected 'omnidirectional' or 'frontal'."
            )
        self._vision_horizontal_fov_deg = float(self._vision_cfg.get('horizontal_fov_deg', 131.0))
        self._vision_half_fov = float(np.deg2rad(self._vision_horizontal_fov_deg / 2.0))
        shared_max_range = float(self._vision_cfg.get('max_range', 5.0))
        self._vision_ball_max_range = float(self._vision_cfg.get('ball_max_range', shared_max_range))
        self._vision_goal_max_range = float(self._vision_cfg.get('goal_max_range', shared_max_range))

        # Noise models
        self._configure_sensor_noise(config.get('sensors', {}).get('noise', 0.0))
        self._configure_motor_noise(config.get('motor', {}).get('noise', 0.0))
        self._configure_vision_noise(config.get('vision', {}).get('noise', {}))

    # ────────────────────────────────────────────────────────────
    #  Noise helpers
    # ────────────────────────────────────────────────────────────

    @staticmethod
    def _ar1_innovation_std(target_std: float, rho: float) -> float:
        target_std = float(max(0.0, target_std))
        rho = float(np.clip(rho, -0.999999, 0.999999))
        return target_std * sqrt(max(0.0, 1.0 - rho * rho))

    def _sample_stationary_ar1(self, target_std: float, size=None):
        target_std = float(max(0.0, target_std))
        if target_std == 0.0:
            if size is None:
                return 0.0
            return np.zeros(size, dtype=float)
        return self._rng.normal(0.0, target_std, size=size)

    def _update_ar1(self, state, target_std: float, rho: float):
        if isinstance(state, np.ndarray):
            innovation_std = self._ar1_innovation_std(target_std, rho)
            return rho * state + self._rng.normal(0.0, innovation_std, size=state.shape)
        innovation_std = self._ar1_innovation_std(target_std, rho)
        return rho * float(state) + float(self._rng.normal(0.0, innovation_std))

    def _configure_sensor_noise(self, noise_cfg):
        self._sensor_noise_cfg = noise_cfg
        self._sensor_noise_legacy = float(noise_cfg) if np.isscalar(noise_cfg) else 0.0
        self._sensor_noise_enabled = False
        self._sensor_noise_model = 'white'
        self._sensor_noise_relative_std = 0.0
        self._sensor_noise_bias_std = 0.0
        self._sensor_noise_rho = 0.0
        self._sensor_bias = np.zeros(len(self._sensor_angles), dtype=float)
        self._sensor_noise_state = np.zeros(len(self._sensor_angles), dtype=float)

        if np.isscalar(noise_cfg):
            self._sensor_noise_enabled = self._sensor_noise_legacy > 0.0
            return

        if not isinstance(noise_cfg, dict):
            raise ValueError("sensors.noise must be either a scalar or a mapping")

        self._sensor_noise_enabled = bool(noise_cfg.get('enabled', False))
        self._sensor_noise_model = str(noise_cfg.get('model', 'correlated')).lower()
        self._sensor_noise_relative_std = float(noise_cfg.get('relative_std', noise_cfg.get('std', 0.0)))
        self._sensor_noise_bias_std = float(noise_cfg.get('bias_std', 0.0))
        self._sensor_noise_rho = float(np.clip(noise_cfg.get('rho', 0.92), -0.999999, 0.999999))

        if self._sensor_noise_enabled and self._sensor_noise_model == 'correlated':
            n = len(self._sensor_angles)
            self._sensor_bias = self._rng.normal(0.0, self._sensor_noise_bias_std, size=n)
            self._sensor_noise_state = self._sample_stationary_ar1(self._sensor_noise_relative_std, size=n)

    def _configure_motor_noise(self, noise_cfg):
        self._motor_noise_cfg = noise_cfg
        self._motor_noise_legacy = float(noise_cfg) if np.isscalar(noise_cfg) else 0.0
        self._motor_noise_enabled = False
        self._motor_noise_model = 'white'
        self._motor_noise_relative_std = 0.0
        self._motor_noise_bias_std = 0.0
        self._motor_noise_rho = 0.0
        self._motor_gain_clip = (0.0, np.inf)
        self._motor_bias = np.zeros(2, dtype=float)
        self._motor_noise_state = np.zeros(2, dtype=float)

        if np.isscalar(noise_cfg):
            self._motor_noise_enabled = self._motor_noise_legacy > 0.0
            return

        if not isinstance(noise_cfg, dict):
            raise ValueError("motor.noise must be either a scalar or a mapping")

        self._motor_noise_enabled = bool(noise_cfg.get('enabled', False))
        self._motor_noise_model = str(noise_cfg.get('model', 'correlated')).lower()
        self._motor_noise_relative_std = float(noise_cfg.get('relative_std', noise_cfg.get('std', 0.0)))
        self._motor_noise_bias_std = float(noise_cfg.get('bias_std', 0.0))
        self._motor_noise_rho = float(np.clip(noise_cfg.get('rho', 0.95), -0.999999, 0.999999))
        gain_clip = noise_cfg.get('gain_clip', [0.75, 1.25])
        if not isinstance(gain_clip, (list, tuple)) or len(gain_clip) != 2:
            raise ValueError("motor.noise.gain_clip must be a 2-element list")
        self._motor_gain_clip = (float(gain_clip[0]), float(gain_clip[1]))

        if self._motor_noise_enabled and self._motor_noise_model == 'correlated':
            self._motor_bias = self._rng.normal(0.0, self._motor_noise_bias_std, size=2)
            self._motor_noise_state = self._sample_stationary_ar1(self._motor_noise_relative_std, size=2)

    def _configure_vision_noise(self, noise_cfg):
        self._vision_noise_enabled = False
        self._vision_noise_model = 'none'
        self._vision_noise_rho = 0.95
        self._vision_ball_dist_bias_std = 0.0
        self._vision_ball_angle_bias_std = 0.0
        self._vision_goal_dist_bias_std = 0.0
        self._vision_goal_angle_bias_std = 0.0
        self._vision_ball_dist_std_far = 0.0
        self._vision_ball_dist_std_near = 0.0
        self._vision_ball_angle_std_far = 0.0
        self._vision_ball_angle_std_near = 0.0
        self._vision_goal_dist_std = 0.0
        self._vision_goal_angle_std = 0.0
        self._vision_near_start = 0.30
        self._vision_near_full = 0.12
        self._vision_ball_dropout_far = 0.0
        self._vision_ball_dropout_near = 0.0
        self._vision_goal_dropout_far = 0.0
        self._vision_goal_dropout_near = 0.0
        self._vision_ball_dist_bias = 0.0
        self._vision_ball_angle_bias = 0.0
        self._vision_goal_dist_bias = 0.0
        self._vision_goal_angle_bias = 0.0
        self._vision_ball_dist_state = None
        self._vision_ball_angle_state = None
        self._vision_goal_dist_state = 0.0
        self._vision_goal_angle_state = 0.0

        if not noise_cfg:
            return
        if not isinstance(noise_cfg, dict):
            raise ValueError("vision.noise must be a mapping")

        self._vision_noise_enabled = bool(noise_cfg.get('enabled', False))
        if not self._vision_noise_enabled:
            return

        def _distance_value(new_key: str, old_key: str, ref_range: float, default: float = 0.0) -> float:
            if new_key in noise_cfg:
                return float(noise_cfg[new_key])
            if old_key in noise_cfg:
                return float(noise_cfg[old_key]) * ref_range
            return float(default)

        def _angle_value(new_key: str, old_key: str, default: float = 0.0) -> float:
            if new_key in noise_cfg:
                return float(noise_cfg[new_key])
            if old_key in noise_cfg:
                return float(noise_cfg[old_key]) * np.pi
            return float(default)

        self._vision_noise_model = str(noise_cfg.get('model', 'correlated_close_range')).lower()
        self._vision_noise_rho = float(np.clip(noise_cfg.get('rho', 0.95), -0.999999, 0.999999))

        self._vision_ball_dist_bias_std = _distance_value(
            'ball_dist_bias_std_m', 'ball_dist_bias_std', self._vision_ball_max_range,
            _distance_value('dist_bias_std_m', 'dist_bias_std', self._vision_ball_max_range, 0.0),
        )
        self._vision_ball_angle_bias_std = _angle_value(
            'ball_angle_bias_std_rad', 'ball_angle_bias_std',
            _angle_value('angle_bias_std_rad', 'angle_bias_std', 0.0),
        )
        self._vision_goal_dist_bias_std = _distance_value(
            'goal_dist_bias_std_m', 'goal_dist_bias_std', self._vision_goal_max_range,
            _distance_value('dist_bias_std_m', 'dist_bias_std', self._vision_goal_max_range, 0.0),
        )
        self._vision_goal_angle_bias_std = _angle_value(
            'goal_angle_bias_std_rad', 'goal_angle_bias_std',
            _angle_value('angle_bias_std_rad', 'angle_bias_std', 0.0),
        )

        self._vision_ball_dist_std_far = _distance_value(
            'ball_dist_std_far_m', 'ball_dist_std_far', self._vision_ball_max_range, 0.0
        )
        self._vision_ball_dist_std_near = _distance_value(
            'ball_dist_std_near_m', 'ball_dist_std_near', self._vision_ball_max_range, self._vision_ball_dist_std_far
        )
        self._vision_ball_angle_std_far = _angle_value(
            'ball_angle_std_far_rad', 'ball_angle_std_far', 0.0
        )
        self._vision_ball_angle_std_near = _angle_value(
            'ball_angle_std_near_rad', 'ball_angle_std_near', self._vision_ball_angle_std_far
        )
        self._vision_goal_dist_std = _distance_value(
            'goal_dist_std_m', 'goal_dist_std', self._vision_goal_max_range, 0.0
        )
        self._vision_goal_angle_std = _angle_value(
            'goal_angle_std_rad', 'goal_angle_std', 0.0
        )

        self._vision_near_start = float(noise_cfg.get('near_start', 0.30))
        self._vision_near_full = float(noise_cfg.get('near_full', 0.12))
        self._vision_ball_dropout_far = float(noise_cfg.get('ball_dropout_far', 0.0))
        self._vision_ball_dropout_near = float(noise_cfg.get('ball_dropout_near', self._vision_ball_dropout_far))
        self._vision_goal_dropout_far = float(noise_cfg.get('goal_dropout_far', 0.0))
        self._vision_goal_dropout_near = float(noise_cfg.get('goal_dropout_near', self._vision_goal_dropout_far))

        self._vision_ball_dist_bias = float(self._rng.normal(0.0, self._vision_ball_dist_bias_std))
        self._vision_ball_angle_bias = float(self._rng.normal(0.0, self._vision_ball_angle_bias_std))
        self._vision_goal_dist_bias = float(self._rng.normal(0.0, self._vision_goal_dist_bias_std))
        self._vision_goal_angle_bias = float(self._rng.normal(0.0, self._vision_goal_angle_bias_std))
        self._vision_goal_dist_state = float(self._sample_stationary_ar1(self._vision_goal_dist_std))
        self._vision_goal_angle_state = float(self._sample_stationary_ar1(self._vision_goal_angle_std))

    def _close_range_alpha(self, distance: float) -> float:
        if distance >= self._vision_near_start:
            return 0.0
        if distance <= self._vision_near_full:
            return 1.0
        denom = max(1e-9, self._vision_near_start - self._vision_near_full)
        return float((self._vision_near_start - distance) / denom)


    @staticmethod
    def _wrap_to_pi(angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

    @staticmethod
    def _normalize_vision_distance(distance: float, max_range: float) -> float:
        if max_range <= 0.0:
            return 1.0
        return float(np.clip(distance, 0.0, max_range) / max_range)

    @staticmethod
    def _normalize_vision_angle(angle: float) -> float:
        return float(np.clip(angle / np.pi, -1.0, 1.0))

    @staticmethod
    def _object_half_angular_span(distance: float, radius: float) -> float:
        if radius <= 0.0 or distance <= 1e-9:
            return 0.0
        ratio = np.clip(radius / distance, 0.0, 1.0)
        return float(np.arcsin(ratio))

    def _goal_half_angular_span(self, target_goal_x: float, target_goal_y: float) -> float:
        half_goal_width = 0.5 * float(getattr(self.pitch, 'goal_width', 0.0))
        center_angle = self._wrap_to_pi(arctan2(target_goal_y - self.y, target_goal_x - self.x) - self.q)
        bottom_angle = self._wrap_to_pi(arctan2((target_goal_y - half_goal_width) - self.y, target_goal_x - self.x) - self.q)
        top_angle = self._wrap_to_pi(arctan2((target_goal_y + half_goal_width) - self.y, target_goal_x - self.x) - self.q)
        unwrapped = np.unwrap(np.array([bottom_angle, center_angle, top_angle], dtype=float))
        center = float(unwrapped[1])
        return float(max(abs(unwrapped[0] - center), abs(unwrapped[2] - center)))

    def _is_visible(self, angle: float, distance: float, max_range: float, half_span: float = 0.0) -> bool:
        if distance > max_range:
            return False
        if self._vision_mode in {'omnidirectional', 'omni'}:
            return True
        return abs(angle) <= self._vision_half_fov + half_span

    def _measure_vision_target(
        self,
        *,
        visible: bool,
        distance: float,
        angle: float,
        max_range: float,
        dist_bias: float,
        angle_bias: float,
        dist_std: float,
        angle_std: float,
        dist_state_attr: str,
        angle_state_attr: str,
    ):
        if not visible:
            return False, max_range, 0.0

        measured_distance = float(distance)
        measured_angle = float(angle)

        if self._vision_noise_enabled:
            if self._vision_noise_model not in {'correlated_close_range', 'correlated', 'white'}:
                raise ValueError(f"Unknown vision.noise.model: {self._vision_noise_model!r}")

            if self._vision_noise_model == 'white':
                dist_noise = float(self._rng.normal(0.0, dist_std))
                angle_noise = float(self._rng.normal(0.0, angle_std))
            else:
                dist_state = getattr(self, dist_state_attr)
                angle_state = getattr(self, angle_state_attr)
                if dist_state is None:
                    dist_state = float(self._sample_stationary_ar1(dist_std))
                if angle_state is None:
                    angle_state = float(self._sample_stationary_ar1(angle_std))

                dist_state = float(self._update_ar1(dist_state, dist_std, self._vision_noise_rho))
                angle_state = float(self._update_ar1(angle_state, angle_std, self._vision_noise_rho))
                setattr(self, dist_state_attr, dist_state)
                setattr(self, angle_state_attr, angle_state)
                dist_noise = dist_state
                angle_noise = angle_state

            measured_distance += dist_bias + dist_noise
            measured_angle = self._wrap_to_pi(measured_angle + angle_bias + angle_noise)

        measured_distance = float(np.clip(measured_distance, 0.0, max_range))
        return True, measured_distance, measured_angle

    # ────────────────────────────────────────────────────────────
    #  IR Sensors (proximity — walls and obstacles)
    # ────────────────────────────────────────────────────────────

    def get_sensor_readings(self, other_robots: list = None, ball=None) -> list:
        """
        Get normalized IR sensor readings.

        Normalization method is configurable via config['sensors']['normalization'].
        Returns one reading per sensor angle.
        """
        directions = np.array(self._sensor_angles) + self.q

        # Cast all rays at once (vectorized against all boundary segments)
        distances = self.pitch.ray_cast_multi(self.x, self.y, directions)

        # Check other robots (ray-circle intersection)
        if other_robots:
            for other in other_robots:
                if other is not self and other.alive:
                    for i, angle in enumerate(directions):
                        d = self._ray_circle_distance(
                            self.x, self.y, float(angle),
                            other.x, other.y, other._robot_radius
                        )
                        if d is not None and d < distances[i]:
                            distances[i] = d

        # Check ball (ray-circle intersection)
        if ball is not None:
            for i, angle in enumerate(directions):
                d = self._ray_circle_distance(
                    self.x, self.y, float(angle),
                    ball.x, ball.y, ball.radius
                )
                if d is not None and d < distances[i]:
                    distances[i] = d

        # Add sensor noise
        if np.isscalar(self._sensor_noise_cfg):
            if self._sensor_noise_legacy > 0:
                noise = self._rng.normal(0.0, distances * self._sensor_noise_legacy)
                distances = distances + noise
        elif self._sensor_noise_enabled:
            if self._sensor_noise_model == 'white':
                noise = self._rng.normal(0.0, distances * self._sensor_noise_relative_std)
                distances = distances + noise
            elif self._sensor_noise_model == 'correlated':
                self._sensor_noise_state = self._update_ar1(
                    self._sensor_noise_state,
                    self._sensor_noise_relative_std,
                    self._sensor_noise_rho,
                )
                gain = 1.0 + self._sensor_bias + self._sensor_noise_state
                distances = distances * gain
            else:
                raise ValueError(f"Unknown sensors.noise.model: {self._sensor_noise_model!r}")

        distances = np.maximum(distances, 0.0)

        # Apply configurable normalization
        normalized = self._normalize(distances, self._sensor_min, self._sensor_max)
        return normalized.tolist()

    # ────────────────────────────────────────────────────────────
    #  Vision inputs (camera — ball and goal detection)
    # ────────────────────────────────────────────────────────────

    def get_vision_inputs(self, ball, target_goal_x: float, target_goal_y: float = 0.0) -> list:
        """
        Simulate ball and goal perception for either a frontal or omnidirectional camera.

        Returns 4 values:
          [0] ball_distance: normalized to [0, 1]  (0 = close, 1 = far/not visible)
          [1] ball_angle:    normalized to [-1, 1] (-1 = -π, 0 = ahead, +1 = +π)
          [2] goal_distance: normalized to [0, 1]  (0 = close, 1 = far/not visible)
          [3] goal_angle:    normalized to [-1, 1]
        """
        ball_dist_norm = 1.0
        ball_angle_norm = 0.0
        goal_dist_norm = 1.0
        goal_angle_norm = 0.0

        # ── Ball ──
        if ball is not None:
            bdx = ball.x - self.x
            bdy = ball.y - self.y
            ball_dist = float(np.hypot(bdx, bdy))
            ball_angle = self._wrap_to_pi(arctan2(bdy, bdx) - self.q)
            ball_half_span = self._object_half_angular_span(ball_dist, getattr(ball, 'radius', 0.0))
            ball_visible = self._is_visible(ball_angle, ball_dist, self._vision_ball_max_range, ball_half_span)

            alpha = self._close_range_alpha(ball_dist)
            ball_dist_target_std = (1.0 - alpha) * self._vision_ball_dist_std_far + alpha * self._vision_ball_dist_std_near
            ball_angle_target_std = (1.0 - alpha) * self._vision_ball_angle_std_far + alpha * self._vision_ball_angle_std_near

            ball_visible, measured_ball_dist, measured_ball_angle = self._measure_vision_target(
                visible=ball_visible,
                distance=ball_dist,
                angle=ball_angle,
                max_range=self._vision_ball_max_range,
                dist_bias=self._vision_ball_dist_bias,
                angle_bias=self._vision_ball_angle_bias,
                dist_std=ball_dist_target_std,
                angle_std=ball_angle_target_std,
                dist_state_attr='_vision_ball_dist_state',
                angle_state_attr='_vision_ball_angle_state',
            )

            if ball_visible and self._vision_noise_enabled:
                p_dropout = (1.0 - alpha) * self._vision_ball_dropout_far + alpha * self._vision_ball_dropout_near
                if self._rng.random() < p_dropout:
                    ball_visible = False

            if ball_visible:
                ball_dist_norm = self._normalize_vision_distance(measured_ball_dist, self._vision_ball_max_range)
                ball_angle_norm = self._normalize_vision_angle(measured_ball_angle)

        # ── Goal ──
        gdx = target_goal_x - self.x
        gdy = target_goal_y - self.y
        goal_dist = float(np.hypot(gdx, gdy))
        goal_angle = self._wrap_to_pi(arctan2(gdy, gdx) - self.q)
        goal_half_span = self._goal_half_angular_span(target_goal_x, target_goal_y)
        goal_visible = self._is_visible(goal_angle, goal_dist, self._vision_goal_max_range, goal_half_span)

        goal_alpha = self._close_range_alpha(goal_dist)
        goal_visible, measured_goal_dist, measured_goal_angle = self._measure_vision_target(
            visible=goal_visible,
            distance=goal_dist,
            angle=goal_angle,
            max_range=self._vision_goal_max_range,
            dist_bias=self._vision_goal_dist_bias,
            angle_bias=self._vision_goal_angle_bias,
            dist_std=self._vision_goal_dist_std,
            angle_std=self._vision_goal_angle_std,
            dist_state_attr='_vision_goal_dist_state',
            angle_state_attr='_vision_goal_angle_state',
        )

        if goal_visible and self._vision_noise_enabled:
            p_goal_dropout = (1.0 - goal_alpha) * self._vision_goal_dropout_far + goal_alpha * self._vision_goal_dropout_near
            if self._rng.random() < p_goal_dropout:
                goal_visible = False

        if goal_visible:
            goal_dist_norm = self._normalize_vision_distance(measured_goal_dist, self._vision_goal_max_range)
            goal_angle_norm = self._normalize_vision_angle(measured_goal_angle)

        return [ball_dist_norm, ball_angle_norm, goal_dist_norm, goal_angle_norm]

    # ────────────────────────────────────────────────────────────
    #  Combined inputs (IR + vision)
    # ────────────────────────────────────────────────────────────

    def get_all_inputs(self, other_robots: list = None, ball=None,
                       target_goal_x: float = 1.40, target_goal_y: float = 0.0) -> list:
        """
        Get all neural network inputs: 8 IR sensors + 4 vision inputs = 12 total.
        """
        ir = self.get_sensor_readings(other_robots=other_robots, ball=ball)
        vision = self.get_vision_inputs(ball, target_goal_x, target_goal_y)
        return ir + vision

    # ────────────────────────────────────────────────────────────
    #  Ray-circle intersection (static helper)
    # ────────────────────────────────────────────────────────────

    @staticmethod
    def _ray_circle_distance(ox: float, oy: float, angle: float,
                             cx: float, cy: float, radius: float):
        """
        Distance from ray origin (ox, oy) in direction `angle` to the surface
        of a circle at (cx, cy) with given radius. Returns None if no hit.
        """
        dx = cos(angle)
        dy = sin(angle)

        fx = ox - cx
        fy = oy - cy

        a = dx * dx + dy * dy
        b = 2 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - radius * radius

        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return None

        sqrt_disc = sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        if t1 > 1e-6:
            return t1
        if t2 > 1e-6:
            return t2
        return None

    # ────────────────────────────────────────────────────────────
    #  Physics update
    # ────────────────────────────────────────────────────────────

    def prepare_update(self):
        """
        Rate-limit wheel commands and compute physical wheel speeds.
        Call this once per control step, before running substeps.

        Returns (left_speed, right_speed) in rad/s and num_substeps.
        """
        self.left_wheel = float(np.clip(self.left_wheel, -1.0, 1.0))
        self.right_wheel = float(np.clip(self.right_wheel, -1.0, 1.0))

        dl = np.clip(self.left_wheel - self.left_wheel_actual, -self._max_cmd_delta, self._max_cmd_delta)
        dr = np.clip(self.right_wheel - self.right_wheel_actual, -self._max_cmd_delta, self._max_cmd_delta)
        self.left_wheel_actual += dl
        self.right_wheel_actual += dr

        left_cmd = self.left_wheel_actual * self._max_wheel_speed
        right_cmd = self.right_wheel_actual * self._max_wheel_speed

        if np.isscalar(self._motor_noise_cfg):
            if self._motor_noise_legacy > 0:
                left_speed = left_cmd * (1 + self._rng.normal(0.0, self._motor_noise_legacy))
                right_speed = right_cmd * (1 + self._rng.normal(0.0, self._motor_noise_legacy))
            else:
                left_speed = left_cmd
                right_speed = right_cmd
        elif self._motor_noise_enabled:
            if self._motor_noise_model == 'white':
                left_speed = left_cmd * (1 + self._rng.normal(0.0, self._motor_noise_relative_std))
                right_speed = right_cmd * (1 + self._rng.normal(0.0, self._motor_noise_relative_std))
            elif self._motor_noise_model == 'correlated':
                self._motor_noise_state = self._update_ar1(
                    self._motor_noise_state,
                    self._motor_noise_relative_std,
                    self._motor_noise_rho,
                )
                gains = 1.0 + self._motor_bias + self._motor_noise_state
                gains = np.clip(gains, self._motor_gain_clip[0], self._motor_gain_clip[1])
                left_speed = left_cmd * gains[0]
                right_speed = right_cmd * gains[1]
            else:
                raise ValueError(f"Unknown motor.noise.model: {self._motor_noise_model!r}")
        else:
            left_speed = left_cmd
            right_speed = right_cmd

        ratio = self._timestep / self._physics_timestep
        num_substeps = int(round(ratio))
        if not np.isclose(num_substeps * self._physics_timestep, self._timestep, atol=1e-12):
            raise ValueError("timestep must be a multiple of physics_timestep")

        return left_speed, right_speed, num_substeps

    def substep(self, left_speed: float, right_speed: float):
        """
        Run a single physics substep. Call num_substeps times per control step.

        Parameters are physical wheel speeds in rad/s from prepare_update().
        """
        v = self._R * (left_speed + right_speed) / 2.0
        omega = self._R * (right_speed - left_speed) / (2.0 * self._L)

        self.x += np.cos(self.q) * v * self._physics_timestep
        self.y += np.sin(self.q) * v * self._physics_timestep
        self.q += omega * self._physics_timestep

    def finalize_update(self):
        """Wrap heading after all substeps. Call once per control step."""
        self.q = float((self.q + np.pi) % (2 * np.pi) - np.pi)

    def update(self):
        """
        Full physics update (convenience method for when no ball interleaving needed).
        Equivalent to: prepare_update → substep × N → finalize_update
        """
        left_speed, right_speed, num_substeps = self.prepare_update()
        for _ in range(num_substeps):
            self.substep(left_speed, right_speed)
        self.finalize_update()

    # ────────────────────────────────────────────────────────────
    #  Collision detection
    # ────────────────────────────────────────────────────────────

    def check_collision(self, other_robots: list = None) -> bool:
        """
        Check and resolve collisions with walls and other robots.

        Wall behavior depends on config['robot']['wall_collision']:
          'die':   robot dies on wall contact (Floreano obstacle avoidance)
          'push':  robot is pushed out of wall (VSSS soccer — default)

        In open mode, pitch.distance_to_boundary() already filters to
        goal-only segments, so no special casing is needed here.
        """
        wall_dist = self.pitch.distance_to_boundary(self.x, self.y)
        wall_hit = False

        if wall_dist < self._robot_radius:
            if self._wall_collision_mode == 'die':
                self.alive = False
                return True
            else:
                # Push robot out of wall (VSSS behavior)
                self._resolve_wall_collision()
                wall_hit = True

        if other_robots:
            for other in other_robots:
                if other is not self and other.alive:
                    dx = other.x - self.x
                    dy = other.y - self.y
                    dist = sqrt(dx * dx + dy * dy)
                    min_dist = self._robot_radius + other._robot_radius
                    if dist < min_dist:
                        if self._wall_collision_mode == 'die':
                            self.alive = False
                            return True
                        else:
                            # Push robots apart
                            if dist > 1e-12:
                                nx = dx / dist
                                ny = dy / dist
                                overlap = min_dist - dist
                                self.x -= nx * overlap * 0.5
                                self.y -= ny * overlap * 0.5
                                other.x += nx * overlap * 0.5
                                other.y += ny * overlap * 0.5

        return wall_hit

    def _resolve_wall_collision(self):
        """Push robot out of nearest solid wall segment.

        In open mode, pitch._solid_segment_mask() already filters
        distance_to_boundary to goal-only segments, so the closest
        segment found here will always be a solid one.
        """
        # Find closest point on boundary
        fx = self.x - self.pitch._seg_x1
        fy = self.y - self.pitch._seg_y1

        seg_len_sq = np.where(self.pitch._seg_len_sq < 1e-12, 1e-12, self.pitch._seg_len_sq)
        t = np.clip(
            (fx * self.pitch._seg_dx + fy * self.pitch._seg_dy) / seg_len_sq,
            0.0, 1.0
        )

        proj_x = self.pitch._seg_x1 + t * self.pitch._seg_dx
        proj_y = self.pitch._seg_y1 + t * self.pitch._seg_dy

        dx = self.x - proj_x
        dy = self.y - proj_y
        dists = np.sqrt(dx * dx + dy * dy)

        # Mask to only solid segments (goal-only in open mode, all in walled)
        dists = np.where(self.pitch._active_segment_mask(solid_only=True), dists, np.inf)

        closest = np.argmin(dists)
        dist = dists[closest]

        if dist < self._robot_radius and dist > 1e-12:
            nx = dx[closest] / dist
            ny = dy[closest] / dist
            overlap = self._robot_radius - dist
            self.x += nx * overlap
            self.y += ny * overlap

        return False

    # ────────────────────────────────────────────────────────────
    #  Convenience queries
    # ────────────────────────────────────────────────────────────

    def get_wall_distance(self) -> float:
        # Distance to the nearest solid wall/goal segment in the active wall mode.
        return self.pitch.distance_to_boundary(self.x, self.y)

    def get_distance_to(self, x: float, y: float) -> float:
        return sqrt((self.x - x) ** 2 + (self.y - y) ** 2)

    def get_distance_to_other_robots(self, other_robots: list) -> float:
        distances = []
        for other in other_robots:
            if other is not self and other.alive:
                distances.append(self.get_distance_to(other.x, other.y))
        return sum(distances) / len(distances) if distances else 0.0

    def get_state(self) -> tuple:
        return (self.x, self.y, self.q)
