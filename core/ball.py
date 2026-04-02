# core/ball.py
#
# Tennis ball physics for the VSSS-style soccer simulation.
#
# This implementation keeps the robot kinematic for simplicity, while making
# ball motion and contact more physically consistent than a pure bounce model.
#
# Documented defaults used where available:
#   - radius, mass: ITF Rules of Tennis (standard ball ranges; midpoint used)
#   - wall_restitution: derived from ITF rebound test, e = sqrt(h_rebound/h_drop)
#   - rolling_friction: Cross (2002), ~0.04 for tennis balls on tested surfaces
#   - inertia_factor: thin spherical shell approximation, I = (2/3) m r^2
#
# Calibrated / setup-dependent parameters:
#   - robot_restitution
#   - wall_friction
#   - robot_friction
#
# Notes:
#   - This is still a simplified 2D model, not a full 3D tennis-ball model.
#   - Vertical bounce, compliance, and robot recoil are intentionally omitted.
#   - The robot remains kinematic; only the ball state is updated by contact.

import numpy as np
from numpy import sqrt


class Ball:
    """
    2D tennis ball with planar translation, vertical-axis spin, rolling
    resistance, and frictional impulse contacts.

    The ball is dynamic; the robot remains kinematic. Contact is therefore a
    simplified one-sided interaction model, but it is substantially more
    realistic than frictionless bounce-only contact.
    """

    def __init__(self, x: float, y: float, config: dict):
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0  # spin about vertical axis (rad/s)

        # Required parameters — KeyError if missing from config
        bc = config['ball']
        self.radius = bc['radius']
        self.mass = bc['mass']

        # Moment of inertia: I = inertia_factor × m × r²
        self.inertia = bc['inertia_factor'] * self.mass * self.radius * self.radius

        # Translational rolling resistance: deceleration = μ_R × g
        self._translational_deceleration = bc['rolling_friction'] * bc['gravity']

        # Contact parameters
        self.wall_restitution = bc['wall_restitution']
        self.robot_restitution = bc['robot_restitution']
        self.wall_friction = bc['wall_friction']
        self.robot_friction = bc['robot_friction']

        self._physics_timestep = config['simulation']['physics_timestep']

        # Wall mode: 'walled' = bounce off all walls, 'open' = only goal nets
        self._wall_mode = config['pitch'].get('wall_mode', 'walled')

        # Optional: spin damping (default 0.0 — spin decays only through contact friction)
        self._spin_damping = bc['spin_damping']

    def substep(self, pitch):
        """
        Single physics substep: move, resolve one wall contact (if any), apply
        translational rolling resistance, and optionally damp spin.
        """
        dt = self._physics_timestep

        # 1. Update position
        self.x += self.vx * dt
        self.y += self.vy * dt

        # 2. Wall collision (impulse + tangential friction)
        self._handle_wall_collisions(pitch)

        # 3. Translational rolling resistance
        speed_sq = self.vx * self.vx + self.vy * self.vy
        if speed_sq > 1e-10:
            speed = sqrt(speed_sq)
            decel = self._translational_deceleration * dt

            if decel >= speed:
                self.vx = 0.0
                self.vy = 0.0
            else:
                factor = (speed - decel) / speed
                self.vx *= factor
                self.vy *= factor
        else:
            self.vx = 0.0
            self.vy = 0.0

        # 4. Optional spin damping
        if self._spin_damping > 0.0:
            if abs(self.omega) < 1e-8:
                self.omega = 0.0
            else:
                damp = max(0.0, 1.0 - self._spin_damping * dt)
                self.omega *= damp
                if abs(self.omega) < 1e-6:
                    self.omega = 0.0

    def update(self, pitch, num_substeps: int):
        for _ in range(num_substeps):
            self.substep(pitch)

    def _handle_wall_collisions(self, pitch):
        """
        Resolve at most one wall contact per substep: the deepest overlap.

        In 'open' mode, only goal-net segments are active — field boundary
        segments are ignored and the ball passes through freely.
        """
        r = self.radius
        if (abs(self.x) < pitch.half_length - r and
            abs(self.y) < pitch.half_width - r):
            return

        fx = self.x - pitch._seg_x1
        fy = self.y - pitch._seg_y1

        seg_len_sq = np.where(pitch._seg_len_sq < 1e-12, 1e-12, pitch._seg_len_sq)
        t = np.clip(
            (fx * pitch._seg_dx + fy * pitch._seg_dy) / seg_len_sq,
            0.0, 1.0
        )

        proj_x = pitch._seg_x1 + t * pitch._seg_dx
        proj_y = pitch._seg_y1 + t * pitch._seg_dy

        dx = self.x - proj_x
        dy = self.y - proj_y
        dists = np.sqrt(dx ** 2 + dy ** 2)

        valid = (dists > 1e-12) & (dists < self.radius)

        # In open mode, only collide with goal-net segments
        if self._wall_mode == 'open':
            valid = valid & pitch._is_goal_segment

        if not np.any(valid):
            return

        overlaps = self.radius - dists
        overlaps[~valid] = -np.inf
        i = int(np.argmax(overlaps))

        dist = dists[i]
        nx = dx[i] / dist
        ny = dy[i] / dist
        tx = -ny
        ty = nx

        overlap = self.radius - dist
        self.x += nx * overlap
        self.y += ny * overlap

        # Contact point velocity on the ball
        ball_contact_vx = self.vx + self.omega * self.radius * ny
        ball_contact_vy = self.vy - self.omega * self.radius * nx

        v_rel_n = ball_contact_vx * nx + ball_contact_vy * ny
        v_rel_t = ball_contact_vx * tx + ball_contact_vy * ty

        jn = 0.0
        if v_rel_n < 0.0:
            jn = -(1.0 + self.wall_restitution) * v_rel_n * self.mass
            self.vx += (jn / self.mass) * nx
            self.vy += (jn / self.mass) * ny

        # Tangential friction impulse + spin coupling
        denom_t = (1.0 / self.mass) + (self.radius * self.radius / self.inertia)
        jt_unc = -v_rel_t / denom_t
        jt_max = self.wall_friction * abs(jn)
        jt = float(np.clip(jt_unc, -jt_max, jt_max)) if jt_max > 0.0 else 0.0

        if jt != 0.0:
            self.vx += (jt / self.mass) * tx
            self.vy += (jt / self.mass) * ty
            self.omega += (-jt * self.radius) / self.inertia

    def handle_robot_collision(self, robot, left_speed: float = None, right_speed: float = None):
        """
        Handle collision with a kinematic robot using normal restitution and
        tangential Coulomb friction.

        The robot is not updated by the collision. To partly account for the
        robot not being infinitely heavy, the impulses applied to the ball are
        scaled by a finite-mass factor based on robot mass.

        Returns True if collision occurred.
        """
        dx = self.x - robot.x
        dy = self.y - robot.y
        min_dist = robot._robot_radius + self.radius

        dist_sq = dx * dx + dy * dy
        if dist_sq >= min_dist * min_dist:
            return False

        dist = sqrt(dist_sq)
        if dist < 1e-12:
            nx = np.cos(robot.q)
            ny = np.sin(robot.q)
            dist = min_dist
        else:
            nx = dx / dist
            ny = dy / dist

        tx = -ny
        ty = nx

        # 1. Position correction
        overlap = max(0.0, min_dist - dist)
        self.x += nx * overlap
        self.y += ny * overlap

        # 2. Robot contact-point velocity (linear + rotational)
        R = robot._R
        L = robot._L
        if left_speed is None or right_speed is None:
            wl = robot.left_wheel_actual * robot._max_wheel_speed
            wr = robot.right_wheel_actual * robot._max_wheel_speed
        else:
            wl = left_speed
            wr = right_speed

        v_linear = R * (wl + wr) / 2.0
        omega_robot = R * (wr - wl) / (2.0 * L)
        r_robot = robot._robot_radius

        contact_vx = np.cos(robot.q) * v_linear + (-omega_robot * r_robot * ny)
        contact_vy = np.sin(robot.q) * v_linear + ( omega_robot * r_robot * nx)

        # 3. Ball contact-point velocity (includes spin)
        ball_contact_vx = self.vx + self.omega * self.radius * ny
        ball_contact_vy = self.vy - self.omega * self.radius * nx

        rel_vx = ball_contact_vx - contact_vx
        rel_vy = ball_contact_vy - contact_vy
        v_rel_n = rel_vx * nx + rel_vy * ny
        v_rel_t = rel_vx * tx + rel_vy * ty

        if v_rel_n >= 0.0:
            return True

        # Finite-mass scale factor for one-sided kinematic-robot approximation.
        mass_factor = robot._mass / (robot._mass + self.mass)

        # Normal impulse
        denom_n = 1.0 / self.mass
        jn = -(1.0 + self.robot_restitution) * v_rel_n / denom_n
        jn *= mass_factor
        self.vx += (jn / self.mass) * nx
        self.vy += (jn / self.mass) * ny

        # Tangential friction impulse + spin coupling
        denom_t = (1.0 / self.mass) + (self.radius * self.radius / self.inertia)
        jt_unc = -v_rel_t / denom_t
        jt_max = self.robot_friction * abs(jn)
        jt = float(np.clip(jt_unc, -jt_max, jt_max)) if jt_max > 0.0 else 0.0
        jt *= mass_factor

        if jt != 0.0:
            self.vx += (jt / self.mass) * tx
            self.vy += (jt / self.mass) * ty
            self.omega += (-jt * self.radius) / self.inertia

        return True

    def enforce_field_boundary(self, pitch):
        """
        Hard boundary enforcement: ensure ball stays inside the playing field.

        Models a rigid wall constraint. Called after robot-ball collision to
        catch cases where the robot pushes the ball past a wall.

        When the ball is clamped to a boundary, ALL velocity is zeroed — the
        ball sits stuck against the wall.

        Returns True if position was clamped.
        Only active in 'walled' mode.
        """
        if self._wall_mode != 'walled':
            return False

        clamped = False
        r = self.radius
        hl = pitch.half_length
        hw = pitch.half_width
        gw = pitch.half_goal_width

        # Sidelines
        if self.y + r > hw:
            self.y = hw - r
            clamped = True
        elif self.y - r < -hw:
            self.y = -hw + r
            clamped = True

        # Endlines (outside goal opening)
        if abs(self.y) > gw:
            if self.x + r > hl:
                self.x = hl - r
                clamped = True
            elif self.x - r < -hl:
                self.x = -hl + r
                clamped = True

        if clamped:
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0

        return clamped

    def get_state(self) -> tuple:
        """Return (x, y, vx, vy, omega) for logging."""
        return (self.x, self.y, self.vx, self.vy, self.omega)

    def get_speed(self) -> float:
        return sqrt(self.vx ** 2 + self.vy ** 2)