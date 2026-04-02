# core/pitch.py
# Scaled-down soccer pitch based on real FIFA dimensions.

# Real FIFA pitch:  105m × 68m
# Our robot pitch:  1.50m × 1.30m  (based on VSSS standard)

# Coordinate system:
#  Origin (0, 0) = center of the pitch
#  X-axis = length (goals at left and right)
#  Y-axis = width

#  Left goal  at x = -length/2
#  Right goal at x = +length/2

# Performance notes:
#  Boundary segments are stored as NumPy arrays for vectorized
#  ray casting and distance queries. This gives ~5-10x speedup
#  over the Python-loop version because all 12 segment tests
#  happen in a single NumPy operation.


import numpy as np


class Pitch:
    # Holds all pitch geometry and provides collision/boundary queries.

    def __init__(self, config: dict):
        pc = config['pitch']

        # ── Field dimensions ────────────────────────────────────────
        self.length = pc['length']
        self.width  = pc['width']

        self.half_length = self.length / 2
        self.half_width  = self.width  / 2

        # ── Goal geometry ───────────────────────────────────────────
        self.goal_width = pc['goal_width']
        self.goal_depth = pc['goal_depth']

        self.half_goal_width = self.goal_width / 2

        self.goal_left_x  = -self.half_length
        self.goal_right_x =  self.half_length

        # ── Goal area (6-yard box equivalent) ───────────────────────
        self.goal_area_width = pc['goal_area_width']
        self.goal_area_depth = pc['goal_area_depth']

        # ── Penalty area (18-yard box equivalent) ───────────────────
        self.penalty_area_width = pc['penalty_area_width']
        self.penalty_area_depth = pc['penalty_area_depth']

        # ── Penalty & center spots ──────────────────────────────────
        self.penalty_spot_dist    = pc['penalty_spot_distance']
        self.center_circle_radius = pc['center_circle_radius']
        self.corner_arc_radius    = pc['corner_arc_radius']

        # ── Wall thickness ──────────────────────────────────────────
        self.wall_thickness = pc.get('wall_thickness', 0.025)

        # ── Wall mode ──────────────────────────────────────────────
        # 'walled': physical walls on all sides (VSSS standard)
        # 'open':   no side/endline walls (ball out of play = trial ends)
        self.wall_mode = pc['wall_mode']

        # ── Pre-compute boundary arrays for vectorized queries ──────
        self._build_boundaries()

    # ────────────────────────────────────────────────────────────────
    #  Boundary geometry
    # ────────────────────────────────────────────────────────────────

    def _build_boundaries(self):
        # Build boundary segments and store as NumPy arrays for fast
        # vectorized ray casting and distance computation.

        # Top-down view (not to scale):

        #    ┌──────────────────────────────────────────────┐
        #    │                                              │
        #┌───┘                                              └───┐
        #│ G │              PLAYING FIELD                   │ G │
        #└───┐                                              ┌───┘
        #    │                                              │
        #    └──────────────────────────────────────────────┘

        # G = goal area (ball and robots can enter)
        
        hl = self.half_length
        hw = self.half_width
        gw = self.half_goal_width
        gd = self.goal_depth

        # List of ((x1,y1), (x2,y2)) — clockwise from top-left
        segments = [
            ((-hl,  hw), (-hl,  gw)),                     # 1:  left side above goal
            ((-hl,  gw), (-hl - gd,  gw)),                # 2:  left goal top
            ((-hl - gd,  gw), (-hl - gd, -gw)),           # 3:  left goal back
            ((-hl - gd, -gw), (-hl, -gw)),                # 4:  left goal bottom
            ((-hl, -gw), (-hl, -hw)),                      # 5:  left side below goal
            ((-hl, -hw), ( hl, -hw)),                      # 6:  bottom wall
            (( hl, -hw), ( hl, -gw)),                      # 7:  right side below goal
            (( hl, -gw), ( hl + gd, -gw)),                # 8:  right goal bottom
            (( hl + gd, -gw), ( hl + gd,  gw)),           # 9:  right goal back
            (( hl + gd,  gw), ( hl,  gw)),                # 10: right goal top
            (( hl,  gw), ( hl,  hw)),                      # 11: right side above goal
            (( hl,  hw), (-hl,  hw)),                      # 12: top wall
        ]

        # Keep list version for visualization compatibility
        self.boundary_segments = segments
        self.num_segments = len(segments)

        # ── Convert to NumPy arrays for vectorized operations ───────
        # Each is shape (N,) where N = 12 segments
        self._seg_x1 = np.array([s[0][0] for s in segments])
        self._seg_y1 = np.array([s[0][1] for s in segments])
        self._seg_x2 = np.array([s[1][0] for s in segments])
        self._seg_y2 = np.array([s[1][1] for s in segments])

        # Precompute segment direction vectors
        self._seg_dx = self._seg_x2 - self._seg_x1
        self._seg_dy = self._seg_y2 - self._seg_y1

        # Precompute squared lengths (for distance_to_boundary)
        self._seg_len_sq = self._seg_dx ** 2 + self._seg_dy ** 2

        # ── Goal vs field-boundary segment classification ──────────
        # Segments (0-based):
        #   0: left side above goal    ← field boundary
        #   1: left goal top           ← goal
        #   2: left goal back          ← goal
        #   3: left goal bottom        ← goal
        #   4: left side below goal    ← field boundary
        #   5: bottom wall             ← field boundary
        #   6: right side below goal   ← field boundary
        #   7: right goal bottom       ← goal
        #   8: right goal back         ← goal
        #   9: right goal top          ← goal
        #  10: right side above goal   ← field boundary
        #  11: top wall                ← field boundary
        self._goal_segment_indices = np.array([1, 2, 3, 7, 8, 9])
        self._is_goal_segment = np.zeros(self.num_segments, dtype=bool)
        self._is_goal_segment[self._goal_segment_indices] = True

    def get_boundary_segments(self):
        # Return list of ((x1,y1),(x2,y2)) wall segments.
        return self.boundary_segments

    # ────────────────────────────────────────────────────────────────
    #  Geometric queries
    # ────────────────────────────────────────────────────────────────

    def is_in_field(self, x, y):
        # Check if point is inside the playing area (field + goals).
        if abs(x) <= self.half_length and abs(y) <= self.half_width:
            return True
        if (-self.half_length - self.goal_depth <= x <= -self.half_length
                and abs(y) <= self.half_goal_width):
            return True
        if (self.half_length <= x <= self.half_length + self.goal_depth
                and abs(y) <= self.half_goal_width):
            return True
        return False

    def is_goal_scored(self, ball_x, ball_y, ball_radius=0.0):
        """
        Check if ball has fully crossed a goal line.

        A goal is scored when the entire ball (including radius) has passed
        the goal line, and the ball is within the goal width.
        This matches real football rules: the whole ball must cross the line.

        Returns: 'left', 'right', or None
        """
        if abs(ball_y) <= self.half_goal_width:
            if ball_x - ball_radius >= self.half_length:
                return 'right'
            if ball_x + ball_radius <= -self.half_length:
                return 'left'
        return None

    def is_ball_out_of_play(self, ball_x, ball_y, ball_radius=0.0):
        """
        Check if ball has left the playing field (open mode only).

        The ball is out of play when its entire body has crossed a sideline
        or an endline outside the goal opening. Returns True if out.

        This is only relevant for wall_mode='open'. With 'walled' mode,
        physical walls prevent the ball from leaving.
        """
        # Crossed sideline (top or bottom)
        if ball_y - ball_radius >= self.half_width:
            return True
        if ball_y + ball_radius <= -self.half_width:
            return True

        # Crossed endline outside goal opening
        if ball_x - ball_radius >= self.half_length and abs(ball_y) > self.half_goal_width:
            return True
        if ball_x + ball_radius <= -self.half_length and abs(ball_y) > self.half_goal_width:
            return True

        return False

    def is_in_penalty_area(self, x, y, side):
        # Check if point is in a penalty area. side = 'left' or 'right'.
        half_pw = self.penalty_area_width / 2
        if abs(y) > half_pw:
            return False
        if side == 'left':
            return -self.half_length <= x <= -self.half_length + self.penalty_area_depth
        else:
            return self.half_length - self.penalty_area_depth <= x <= self.half_length

    def is_in_goal_area(self, x, y, side):
        # Check if point is in a goal area (6-yard box). side = 'left' or 'right'.
        half_gaw = self.goal_area_width / 2
        if abs(y) > half_gaw:
            return False
        if side == 'left':
            return -self.half_length <= x <= -self.half_length + self.goal_area_depth
        else:
            return self.half_length - self.goal_area_depth <= x <= self.half_length

    def get_kickoff_position(self):
        return (0.0, 0.0)

    def get_penalty_spot(self, side):
        if side == 'left':
            return (-self.half_length + self.penalty_spot_dist, 0.0)
        return (self.half_length - self.penalty_spot_dist, 0.0)

    def get_goal_center(self, side):
        if side == 'left':
            return (-self.half_length, 0.0)
        return (self.half_length, 0.0)

    def get_goal_posts(self, side):
        gx = -self.half_length if side == 'left' else self.half_length
        return ((gx, self.half_goal_width), (gx, -self.half_goal_width))

    # ────────────────────────────────────────────────────────────────
    #  Boundary masks and vectorized geometry helpers
    # ────────────────────────────────────────────────────────────────

    def _active_segment_mask(self, solid_only: bool = True):
        """
        Return a boolean mask for the boundary segments that should be treated
        as solid for the current query.

        solid_only=True  -> mode-aware solid geometry
                            ('walled' = all 12 segments, 'open' = goal only)
        solid_only=False -> all 12 pitch segments, regardless of wall mode
        """
        if solid_only and self.wall_mode == 'open':
            return self._is_goal_segment
        return np.ones(self.num_segments, dtype=bool)
    
    def _solid_segment_mask(self):
        return self._active_segment_mask(solid_only=True)

    def _distance_to_segments(self, x, y, mask):
        fx = x - self._seg_x1
        fy = y - self._seg_y1

        seg_len_sq = np.where(self._seg_len_sq < 1e-12, 1e-12, self._seg_len_sq)

        # Project point onto each segment, clamped to [0, 1]
        t = np.clip(
            (fx * self._seg_dx + fy * self._seg_dy) / seg_len_sq,
            0.0, 1.0
        )

        proj_x = self._seg_x1 + t * self._seg_dx
        proj_y = self._seg_y1 + t * self._seg_dy

        dists = np.sqrt((x - proj_x) ** 2 + (y - proj_y) ** 2)
        dists = np.where(mask, dists, np.inf)
        return float(np.min(dists))

    # ────────────────────────────────────────────────────────────────
    #  Vectorized ray casting (for sensors)
    # ────────────────────────────────────────────────────────────────

    def ray_cast(self, ox, oy, angle):
        # Cast a single ray from (ox, oy) in direction `angle`.
        # Returns distance to the nearest solid boundary segment.

        dx = np.cos(angle)
        dy = np.sin(angle)
        mask = self._active_segment_mask(solid_only=True)

        denom = dx * self._seg_dy - dy * self._seg_dx

        parallel = np.abs(denom) < 1e-12
        safe_denom = np.where(parallel, 1.0, denom)

        fx = self._seg_x1 - ox
        fy = self._seg_y1 - oy

        t = (fx * self._seg_dy - fy * self._seg_dx) / safe_denom
        u = (fx * dy - fy * dx) / safe_denom

        valid = mask & (~parallel) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0)

        hits = np.where(valid, t, np.inf)
        return float(np.min(hits))

    def ray_cast_multi(self, ox, oy, angles):
        # Cast multiple rays at once from (ox, oy).
        # Returns array of distances, one per angle.

        angles = np.asarray(angles)
        dx = np.cos(angles)
        dy = np.sin(angles)
        mask = self._active_segment_mask(solid_only=True)[np.newaxis, :]

        dx_2d = dx[:, np.newaxis]
        dy_2d = dy[:, np.newaxis]

        seg_dx = self._seg_dx[np.newaxis, :]
        seg_dy = self._seg_dy[np.newaxis, :]

        denom = dx_2d * seg_dy - dy_2d * seg_dx

        parallel = np.abs(denom) < 1e-12
        safe_denom = np.where(parallel, 1.0, denom)

        fx = self._seg_x1[np.newaxis, :] - ox
        fy = self._seg_y1[np.newaxis, :] - oy

        t = (fx * seg_dy - fy * seg_dx) / safe_denom
        u = (fx * dy_2d - fy * dx_2d) / safe_denom

        valid = mask & (~parallel) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0)
        hits = np.where(valid, t, np.inf)

        return np.min(hits, axis=1)

    # ────────────────────────────────────────────────────────────────
    #  Vectorized distance to boundary
    # ────────────────────────────────────────────────────────────────

    def distance_to_boundary(self, x, y, solid_only: bool = True):
        """
        Shortest distance from point (x, y) to boundary segments.

        solid_only=True  -> mode-aware solid geometry
                            ('walled' = all segments, 'open' = goal only)
        solid_only=False -> all 12 pitch segments regardless of wall mode
        """
        mask = self._active_segment_mask(solid_only=solid_only)
        return self._distance_to_segments(x, y, mask)

    # ────────────────────────────────────────────────────────────────
    #  Summary
    # ────────────────────────────────────────────────────────────────

    def __repr__(self):
        return (
            f"Pitch({self.length}m × {self.width}m, "
            f"goals={self.goal_width}m wide × {self.goal_depth}m deep)"
        )