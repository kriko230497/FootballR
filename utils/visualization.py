# utils/visualization.py
#
# All pitch drawing, trajectory plotting, and animation in one file.
# Merged from pitch_visualization.py + visualization.py.
#
# Key change: draw_pitch accepts an optional `view_padding` parameter,
# and plot_trajectory / animate_trajectory auto-expand the view to
# encompass the full robot trajectory even when it leaves the pitch.

import builtins
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
from numpy import cos, sin

from core.pitch import Pitch


# ═══════════════════════════════════════════════════════════════
#  Pitch drawing (formerly pitch_visualization.py)
# ═══════════════════════════════════════════════════════════════

def draw_pitch(ax, pitch, show_dimensions=False, view_padding=0.15):
    """
    Draw the full soccer pitch on a matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    pitch : core.pitch.Pitch
    show_dimensions : bool — annotate key dimensions on the drawing
    view_padding : float — extra space beyond pitch + goals (meters).
                   Increase this to see robots that leave the field.
    """
    hl = pitch.half_length
    hw = pitch.half_width
    gw = pitch.half_goal_width
    gd = pitch.goal_depth

    # ── Colours ─────────────────────────────────────────────────
    GRASS        = '#2E8B57'
    GRASS_STRIPE = '#3CA065'
    LINE_COLOR   = 'white'
    LINE_WIDTH   = 1.5
    GOAL_COLOR   = '#DDDDDD'
    SPOT_COLOR   = 'white'
    DIM_COLOR    = '#AAAAAA'

    # ── Background ──────────────────────────────────────────────
    ax.set_xlim(-hl - gd - view_padding, hl + gd + view_padding)
    ax.set_ylim(-hw - view_padding, hw + view_padding)
    ax.set_aspect('equal')
    ax.set_facecolor(GRASS)

    # Grass stripes
    num_stripes = 12
    stripe_width = pitch.length / num_stripes
    for i in range(num_stripes):
        if i % 2 == 0:
            stripe = patches.Rectangle(
                (-hl + i * stripe_width, -hw),
                stripe_width, pitch.width,
                facecolor=GRASS_STRIPE, edgecolor='none', zorder=0
            )
            ax.add_patch(stripe)

    # ── Field outline ───────────────────────────────────────────
    field_rect = patches.Rectangle(
        (-hl, -hw), pitch.length, pitch.width,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH + 0.5, zorder=2
    )
    ax.add_patch(field_rect)

    # ── Center line ─────────────────────────────────────────────
    ax.plot([0, 0], [-hw, hw], color=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2)

    # ── Center circle ───────────────────────────────────────────
    center_circle = patches.Circle(
        (0, 0), pitch.center_circle_radius,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(center_circle)

    # ── Center spot ─────────────────────────────────────────────
    ax.plot(0, 0, 'o', color=SPOT_COLOR, markersize=4, zorder=3)

    # ── Goal areas (6-yard boxes) ───────────────────────────────
    ga_hw = pitch.goal_area_width / 2
    ga_d  = pitch.goal_area_depth

    left_ga = patches.Rectangle(
        (-hl, -ga_hw), ga_d, pitch.goal_area_width,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(left_ga)

    right_ga = patches.Rectangle(
        (hl - ga_d, -ga_hw), ga_d, pitch.goal_area_width,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(right_ga)

    # ── Penalty areas (18-yard boxes) ───────────────────────────
    pa_hw = pitch.penalty_area_width / 2
    pa_d  = pitch.penalty_area_depth

    left_pa = patches.Rectangle(
        (-hl, -pa_hw), pa_d, pitch.penalty_area_width,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(left_pa)

    right_pa = patches.Rectangle(
        (hl - pa_d, -pa_hw), pa_d, pitch.penalty_area_width,
        fill=False, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(right_pa)

    # ── Penalty spots ───────────────────────────────────────────
    ps_left  = pitch.get_penalty_spot('left')
    ps_right = pitch.get_penalty_spot('right')
    ax.plot(*ps_left,  'o', color=SPOT_COLOR, markersize=3, zorder=3)
    ax.plot(*ps_right, 'o', color=SPOT_COLOR, markersize=3, zorder=3)

    # ── Penalty arcs ────────────────────────────────────────────
    arc_angle_left = np.degrees(np.arccos(
        min(1.0, (pa_d - pitch.penalty_spot_dist) / pitch.center_circle_radius)
    )) if pitch.center_circle_radius > 0 else 90
    left_arc = patches.Arc(
        ps_left, pitch.center_circle_radius * 2, pitch.center_circle_radius * 2,
        angle=0, theta1=-arc_angle_left, theta2=arc_angle_left,
        edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(left_arc)

    right_arc = patches.Arc(
        ps_right, pitch.center_circle_radius * 2, pitch.center_circle_radius * 2,
        angle=180, theta1=-arc_angle_left, theta2=arc_angle_left,
        edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
    )
    ax.add_patch(right_arc)

    # ── Corner arcs ─────────────────────────────────────────────
    cr = pitch.corner_arc_radius
    corners = [
        ((-hl, -hw),   0,  90),
        ((-hl,  hw), 270, 360),
        (( hl, -hw),  90, 180),
        (( hl,  hw), 180, 270),
    ]
    for (cx, cy), t1, t2 in corners:
        arc = patches.Arc(
            (cx, cy), cr * 2, cr * 2,
            angle=0, theta1=t1, theta2=t2,
            edgecolor=LINE_COLOR, linewidth=LINE_WIDTH, zorder=2
        )
        ax.add_patch(arc)

    # ── Goals ───────────────────────────────────────────────────
    left_goal = patches.Rectangle(
        (-hl - gd, -gw), gd, pitch.goal_width,
        facecolor=GOAL_COLOR, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH,
        alpha=0.5, zorder=1
    )
    ax.add_patch(left_goal)

    right_goal = patches.Rectangle(
        (hl, -gw), gd, pitch.goal_width,
        facecolor=GOAL_COLOR, edgecolor=LINE_COLOR, linewidth=LINE_WIDTH,
        alpha=0.5, zorder=1
    )
    ax.add_patch(right_goal)

    # ── Goal-line openings ──────────────────────────────────────
    for side_x in [-hl, hl]:
        ax.plot([side_x, side_x], [-gw, gw],
                color=LINE_COLOR, linewidth=LINE_WIDTH + 1, linestyle='--',
                alpha=0.4, zorder=2)

    # ── Dimension annotations (optional) ────────────────────────
    if show_dimensions:
        fontsize = 6
        ax.annotate('', xy=(hl, -hw - 0.06), xytext=(-hl, -hw - 0.06),
                    arrowprops=dict(arrowstyle='<->', color=DIM_COLOR, lw=0.8))
        ax.text(0, -hw - 0.09, f'{pitch.length:.2f}m', ha='center',
                fontsize=fontsize, color=DIM_COLOR)

        ax.annotate('', xy=(hl + gd + 0.06, hw), xytext=(hl + gd + 0.06, -hw),
                    arrowprops=dict(arrowstyle='<->', color=DIM_COLOR, lw=0.8))
        ax.text(hl + gd + 0.09, 0, f'{pitch.width:.2f}m', ha='left',
                fontsize=fontsize, color=DIM_COLOR, rotation=90, va='center')

        gx = -hl - gd - 0.04
        ax.annotate('', xy=(gx, gw), xytext=(gx, -gw),
                    arrowprops=dict(arrowstyle='<->', color=DIM_COLOR, lw=0.8))
        ax.text(gx - 0.03, 0, f'{pitch.goal_width:.2f}m', ha='right',
                fontsize=fontsize, color=DIM_COLOR, rotation=90, va='center')

    # ── Clean up axes ───────────────────────────────────────────
    ax.set_xlabel('X (meters)', fontsize=8)
    ax.set_ylabel('Y (meters)', fontsize=8)
    ax.tick_params(labelsize=7)

    return ax


def _draw_robot(ax, x, y, q, index, body_color, accent_color, robot_radius):
    """Draw a single robot with direction indicator and index label."""
    body = patches.Circle((x, y), robot_radius,
                          facecolor=body_color, edgecolor='none',
                          zorder=5, alpha=0.9)
    ax.add_patch(body)

    spread = 0.45
    base_dist = robot_radius * 0.45
    tip_x = x + cos(q) * robot_radius
    tip_y = y + sin(q) * robot_radius
    lx = x + cos(q + spread) * base_dist
    ly = y + sin(q + spread) * base_dist
    rx = x + cos(q - spread) * base_dist
    ry = y + sin(q - spread) * base_dist

    triangle = plt.Polygon(
        [[tip_x, tip_y], [lx, ly], [rx, ry]],
        facecolor=accent_color, edgecolor='none',
        zorder=6, alpha=0.9
    )
    ax.add_patch(triangle)

    ax.text(x, y, str(index), ha='center', va='center',
            fontsize=5, color=accent_color, fontweight='bold', zorder=7)


def draw_robots_on_pitch(ax, robots_blue=None, robots_yellow=None, ball=None,
                         robot_radius=0.0704, ball_radius=0.0335):
    """
    Overlay robots and ball on top of a drawn pitch.

    Parameters
    ----------
    robots_blue : list of (x, y, theta)
    robots_yellow : list of (x, y, theta)
    ball : (x, y) or None
    robot_radius : float
    ball_radius : float
    """
    if robots_blue:
        for i, (x, y, q) in enumerate(robots_blue):
            _draw_robot(ax, x, y, q, i, '#2196F3', 'white', robot_radius)

    if robots_yellow:
        for i, (x, y, q) in enumerate(robots_yellow):
            _draw_robot(ax, x, y, q, i, '#FDD835', '#333', robot_radius)

    if ball is not None:
        bx, by = ball
        ball_patch = patches.Circle((bx, by), ball_radius,
                                    facecolor='#CCE633', edgecolor='none',
                                    zorder=8)
        ax.add_patch(ball_patch)


def render_pitch_standalone(pitch, title='Robot Soccer Pitch', show_dimensions=True,
                            robots_blue=None, robots_yellow=None, ball=None,
                            robot_radius=0.0704, save_path=None):
    """
    Render a complete pitch image with optional robots and ball.
    """
    fig, ax = plt.subplots(figsize=(12, 9))
    draw_pitch(ax, pitch, show_dimensions=show_dimensions)
    draw_robots_on_pitch(ax, robots_blue, robots_yellow, ball, robot_radius)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"Pitch saved to {save_path}")

    return fig, ax


# ═══════════════════════════════════════════════════════════════
#  View-bounds helper
# ═══════════════════════════════════════════════════════════════

def _compute_view_padding(pitch, trajectory, ball_trajectory=None, min_padding=0.15):
    """
    Compute the view_padding needed so that every robot and ball position
    is visible, even if they leave the pitch.

    Returns a single float: the padding to pass to draw_pitch().
    """
    hl = pitch.half_length
    hw = pitch.half_width
    gd = pitch.goal_depth

    # Start with default padding
    pad_x = min_padding
    pad_y = min_padding

    if trajectory:
        xs = [t[0] for t in trajectory]
        ys = [t[1] for t in trajectory]
        # How far past the goal-line edge does the robot go?
        pad_x = max(pad_x, max(abs(x) for x in xs) - hl - gd + min_padding)
        pad_y = max(pad_y, max(abs(y) for y in ys) - hw + min_padding)

    if ball_trajectory:
        bxs = [b[0] for b in ball_trajectory]
        bys = [b[1] for b in ball_trajectory]
        pad_x = max(pad_x, max(abs(x) for x in bxs) - hl - gd + min_padding)
        pad_y = max(pad_y, max(abs(y) for y in bys) - hw + min_padding)

    # Use the larger of the two so the aspect ratio stays clean
    return max(pad_x, pad_y)


# ═══════════════════════════════════════════════════════════════
#  Results / fitness plot
# ═══════════════════════════════════════════════════════════════

def plot_results(result, show: bool = True, save_dir: str = 'results'):
    """Plot fitness history and population statistics from an EvolutionResult."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(result.fitness_history)
    axes[0].set_title('Best Fitness per Generation')
    axes[0].set_xlabel('Generation')
    axes[0].set_ylabel('Fitness')
    axes[0].grid(True, alpha=0.3)

    means = [s['mean'] for s in result.generation_stats]
    stds = [s['std'] for s in result.generation_stats]
    gens = range(len(means))
    axes[1].plot(gens, means, label='Mean')
    axes[1].fill_between(
        gens,
        [m - s for m, s in zip(means, stds)],
        [m + s for m, s in zip(means, stds)],
        alpha=0.3, label='±1 std'
    )
    axes[1].set_title('Population Statistics')
    axes[1].set_xlabel('Generation')
    axes[1].set_ylabel('Fitness')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'fitness_plot.png')
    plt.savefig(save_path, dpi=150)
    print(f"Fitness plot saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ═══════════════════════════════════════════════════════════════
#  Static trajectory plot
# ═══════════════════════════════════════════════════════════════

def plot_trajectory(trajectory, config, save_path='results/trajectory_plot.png',
                    ball_trajectory=None, goal_scored=None):
    """
    Static plot of robot trajectory on the football pitch.
    View auto-expands to keep the robot visible even off-field.
    """
    pitch = Pitch(config)
    robot_radius = config['robot']['body_radius']
    ball_radius = config['ball']['radius']

    # Auto-expand view to fit trajectory
    padding = _compute_view_padding(pitch, trajectory, ball_trajectory)

    fig, ax = plt.subplots(figsize=(10, 8))
    draw_pitch(ax, pitch, show_dimensions=False, view_padding=padding)

    # ── Ball trajectory ──
    if ball_trajectory and len(ball_trajectory) > 1:
        bxs = [b[0] for b in ball_trajectory]
        bys = [b[1] for b in ball_trajectory]

        for i in range(1, len(bxs)):
            progress = i / len(bxs)
            color = (0.7, 0.8 * (1 - progress) + 0.1, 0.0, 0.4)
            ax.plot(bxs[i-1:i+1], bys[i-1:i+1], '-', color=color,
                    linewidth=1.0, zorder=3)

        ax.plot(bxs[0], bys[0], 'o', color='#B8CC2E', markersize=6,
                zorder=7, label='Ball start')

        ball_final = patches.Circle(
            (bxs[-1], bys[-1]), ball_radius,
            facecolor='#CCE633', edgecolor='none', zorder=8
        )
        ax.add_patch(ball_final)

    # ── Robot trajectory ──
    if trajectory:
        xs = [t[0] for t in trajectory]
        ys = [t[1] for t in trajectory]

        for i in range(1, len(xs)):
            progress = i / len(xs)
            color = (progress, 0.2, 1 - progress, 0.6)
            ax.plot(xs[i-1:i+1], ys[i-1:i+1], '-', color=color,
                    linewidth=1.5, zorder=4)

        ax.plot(xs[0], ys[0], 'o', color='#00FF00', markersize=8,
                zorder=6, label='Robot start')
        ax.plot(xs[-1], ys[-1], 's', color='#FF0000', markersize=8,
                zorder=6, label='Robot end')

        xf, yf, qf = trajectory[-1]
        draw_robots_on_pitch(ax, robots_blue=[(xf, yf, qf)],
                             robot_radius=robot_radius)

    # ── Goal indicator ──
    if goal_scored is not None:
        title = f'Best Robot Trajectory — GOAL ({goal_scored} side)!'
        ax.set_title(title, fontsize=13, fontweight='bold', color='green')
    else:
        ax.set_title('Best Robot Trajectory', fontsize=13, fontweight='bold')

    ax.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"Trajectory plot saved to {save_path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
#  Animated trajectory
# ═══════════════════════════════════════════════════════════════

def animate_trajectory(trajectory, config, playback_speed: float = 1.0,
                       ball_trajectory=None, goal_scored=None):
    """
    Animate robot and ball trajectory on the football pitch.
    View auto-expands to keep the robot visible even off-field.

    Parameters
    ----------
    trajectory       : list of (x, y, q) for robot
    config           : config dict
    playback_speed   : 1.0 = real-time, 2.0 = 2x faster
    ball_trajectory  : list of (bx, by) for ball, same length as trajectory
    goal_scored      : None or 'left'/'right'
    """
    pitch = Pitch(config)
    sensor_angles = config['sensors']['angles']
    robot_radius = config['robot']['body_radius']
    ball_radius = config['ball']['radius']
    SENSOR_LENGTH = 0.2

    dt = float(config['simulation']['timestep'])
    stride = int(config['simulation'].get('trajectory_stride', 1))

    speed = float(playback_speed)
    if speed <= 0:
        speed = 1e-9

    interval_ms = int(round(1000 * dt * stride / speed))
    interval_ms = builtins.max(1, interval_ms)

    num_frames = len(trajectory)
    has_ball = ball_trajectory is not None and len(ball_trajectory) > 0
    if has_ball:
        num_frames = min(num_frames, len(ball_trajectory))

    # Auto-expand view to fit trajectory
    padding = _compute_view_padding(pitch, trajectory, ball_trajectory)

    fig, ax = plt.subplots(figsize=(10, 8))
    draw_pitch(ax, pitch, show_dimensions=False, view_padding=padding)

    # ── Robot body ──
    robot_body = patches.Circle(
        (0, 0), robot_radius,
        facecolor='#2196F3', edgecolor='none',
        zorder=5, alpha=0.9
    )
    ax.add_patch(robot_body)

    # ── Direction indicator (triangle wedge) ──
    robot_triangle = plt.Polygon(
        [[0, 0], [0, 0], [0, 0]],
        facecolor='white', edgecolor='none',
        zorder=6, alpha=0.9
    )
    ax.add_patch(robot_triangle)

    # ── Vision overlay ──
    vision_cfg = config.get('vision', {})
    vision_mode = str(vision_cfg.get('mode', 'omnidirectional')).lower()
    vision_fov_deg = float(vision_cfg.get('horizontal_fov_deg', 131.0))
    ball_max_range = float(vision_cfg.get('ball_max_range',
                           vision_cfg.get('max_range', 5.0)))
    goal_max_range = float(vision_cfg.get('goal_max_range',
                           vision_cfg.get('max_range', 5.0)))

    # FOV wedge (frontal) or full circle (omni)
    if vision_mode in {'frontal', 'front'}:
        fov_wedge = patches.Wedge(
            (0, 0), ball_max_range, 0, 0,
            facecolor='#4CAF50', edgecolor='none',
            alpha=0.08, zorder=2
        )
        ax.add_patch(fov_wedge)
    else:
        fov_wedge = patches.Circle(
            (0, 0), ball_max_range,
            facecolor='#4CAF50', edgecolor='none',
            alpha=0.08, zorder=2
        )
        ax.add_patch(fov_wedge)

    # Ball detection range circle (dashed)
    range_circle = patches.Circle(
        (0, 0), ball_max_range,
        facecolor='none', edgecolor='#888888',
        linestyle='--', linewidth=0.8,
        alpha=0.4, zorder=2
    )
    ax.add_patch(range_circle)

    # ── Sensor lines ──
    robot_sensors = [
        ax.plot([], [], 'r-', linewidth=1, alpha=0.5)[0]
        for _ in sensor_angles
    ]

    # ── Robot trail ──
    robot_trail, = ax.plot([], [], '-', color='#2196F3', alpha=0.4,
                           linewidth=1.2, zorder=4, label='Robot')
    trail_x, trail_y = [], []

    # ── Ball ──
    if has_ball:
        ball_body = patches.Circle(
            (0, 0), ball_radius,
            facecolor='#CCE633', edgecolor='none',
            zorder=8
        )
        ax.add_patch(ball_body)

        ball_trail, = ax.plot([], [], '-', color='#B8CC2E', alpha=0.3,
                              linewidth=1.0, zorder=3, label='Ball')
        ball_trail_x, ball_trail_y = [], []
    else:
        ball_body = None
        ball_trail = None
        ball_trail_x, ball_trail_y = [], []

    ax.legend(loc='upper right', fontsize=8)

    def init():
        robot_body.center = (-999, -999)
        robot_triangle.set_xy([[-999, -999], [-999, -999], [-999, -999]])
        robot_trail.set_data([], [])
        range_circle.center = (-999, -999)
        if vision_mode in {'frontal', 'front'}:
            fov_wedge.set_center((-999, -999))
        else:
            fov_wedge.center = (-999, -999)
        for line in robot_sensors:
            line.set_data([], [])
        artists = [robot_body, robot_triangle, robot_trail,
                   fov_wedge, range_circle] + robot_sensors
        if ball_body is not None:
            ball_body.center = (-999, -999)
            ball_trail.set_data([], [])
            artists += [ball_body, ball_trail]
        return artists

    def animate(frame):
        x, y, q = trajectory[frame]

        # ── Update robot ──
        robot_body.center = (x, y)

        spread = 0.45
        base_dist = robot_radius * 0.45
        tip_x = x + cos(q) * robot_radius
        tip_y = y + sin(q) * robot_radius
        lx = x + cos(q + spread) * base_dist
        ly = y + sin(q + spread) * base_dist
        rx = x + cos(q - spread) * base_dist
        ry = y + sin(q - spread) * base_dist
        robot_triangle.set_xy([[tip_x, tip_y], [lx, ly], [rx, ry]])

        # ── Update vision overlay ──
        range_circle.center = (x, y)

        if vision_mode in {'frontal', 'front'}:
            # Wedge angles: matplotlib uses degrees, CCW from +x
            heading_deg = float(np.degrees(q))
            half_fov = vision_fov_deg / 2.0
            fov_wedge.set_center((x, y))
            fov_wedge.set_theta1(heading_deg - half_fov)
            fov_wedge.set_theta2(heading_deg + half_fov)
        else:
            fov_wedge.center = (x, y)

        # Check ball visibility and color the FOV accordingly
        ball_visible = False
        if has_ball and frame < len(ball_trajectory):
            bx_f, by_f = ball_trajectory[frame]
            dist_to_ball = np.hypot(bx_f - x, by_f - y)
            ball_angle = np.arctan2(by_f - y, bx_f - x) - q
            ball_angle = (ball_angle + np.pi) % (2 * np.pi) - np.pi

            if dist_to_ball <= ball_max_range:
                if vision_mode in {'frontal', 'front'}:
                    half_fov_rad = np.radians(vision_fov_deg / 2.0)
                    ball_visible = abs(ball_angle) <= half_fov_rad
                else:
                    ball_visible = True

        if ball_visible:
            fov_wedge.set_facecolor('#4CAF50')  # green
            fov_wedge.set_alpha(0.12)
        else:
            fov_wedge.set_facecolor('#F44336')  # red
            fov_wedge.set_alpha(0.08)

        for i, angle_offset in enumerate(sensor_angles):
            direction = q + angle_offset
            end_x = x + cos(direction) * SENSOR_LENGTH
            end_y = y + sin(direction) * SENSOR_LENGTH
            robot_sensors[i].set_data([x, end_x], [y, end_y])

        trail_x.append(x)
        trail_y.append(y)
        robot_trail.set_data(trail_x, trail_y)

        # ── Update ball ──
        artists = [robot_body, robot_triangle, robot_trail,
                   fov_wedge, range_circle] + robot_sensors
        if has_ball and frame < len(ball_trajectory):
            bx, by = ball_trajectory[frame]
            ball_body.center = (bx, by)

            ball_trail_x.append(bx)
            ball_trail_y.append(by)
            ball_trail.set_data(ball_trail_x, ball_trail_y)
            artists += [ball_body, ball_trail]

        # ── Title ──
        title = f'Step {frame + 1}/{num_frames}'
        if goal_scored is not None and frame == num_frames - 1:
            title += f'  —  GOAL!'
        ax.set_title(title, fontsize=12, fontweight='bold')

        return artists

    ani = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=num_frames,
        interval=interval_ms,
        blit=True,
        repeat=False
    )
    plt.show()