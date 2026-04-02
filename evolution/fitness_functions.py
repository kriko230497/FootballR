# evolution/fitness_functions.py
#
# Fitness functions for evolutionary robotics.
#
# Three fitness functions for the thesis:
#
#   'floreano'              Obstacle avoidance (Floreano & Mondada, 1996)
#   'penalty_informative'   Dense reward for penalty kicks (thesis stage 1)
#   'penalty_sparse'        Sparse reward for penalty kicks (thesis stages 2-3)

from numpy import sqrt


# ═══════════════════════════════════════════════════════════
#  1. FLOREANO — Obstacle avoidance
#     Floreano & Mondada (1996)
# ═══════════════════════════════════════════════════════════

def make_floreano_fitness(max_steps: int, pitch_area: float,
                          cell_size: float, coverage_weight: float = 0.3):
    """
    Floreano & Mondada (1996) obstacle avoidance fitness.

    Φ = V × (1 - √ΔV) × (1 - IR_max)

    Components:
      V:      forward speed (higher = better)
      ΔV:     wheel speed difference (lower = better, rewards straight driving)
      IR_max: strongest sensor activation (lower = better, rewards wall distance)

    Plus area-coverage bonus to reward exploration.
    """
    max_cells = pitch_area / (cell_size * cell_size)

    def fitness_fn(metrics: dict) -> float:
        wheel_speeds = metrics['wheel_speeds']
        sensor_readings = metrics['sensor_readings']
        steps = len(wheel_speeds)

        if steps == 0:
            return 0.0

        total_phi = 0.0
        for (left, right), readings in zip(wheel_speeds, sensor_readings):
            v_speed = max(0.0, (left + right) / 2.0)
            delta_v = abs(left - right) / 2.0

            activations = [1.0 - r for r in readings]
            l2_norm = sqrt(sum(a * a for a in activations))
            if l2_norm > 0:
                ir_max = max(a / l2_norm for a in activations)
            else:
                ir_max = 0.0

            total_phi += v_speed * (1.0 - sqrt(delta_v)) * (1.0 - ir_max)

        base = total_phi / steps
        survival = steps / max_steps
        coverage = metrics['area_coverage'] / max_cells

        return base * survival + coverage_weight * coverage

    return fitness_fn


# ═══════════════════════════════════════════════════════════
#  2. PENALTY KICK — INFORMATIVE (dense reward)
#     Thesis stage 1: baseline with shaped fitness
# ═══════════════════════════════════════════════════════════

from numpy import sqrt


def make_penalty_informative(max_steps: int, pitch_half_length: float,
                             pitch_half_width: float,
                             goal_bonus: float = 10.0,
                             touch_bonus: float = 0.5,
                             approach_weight: float = 1.0,
                             ball_to_goal_weight: float = 2.0):
    """
    Dense fitness for penalty kicks. Gives continuous gradient toward scoring.

    Components:
      1. Ball progress: how much closer the ball got to the intended goal
         relative to its initial distance
      2. Approach:      how close the robot was to the ball on average
      3. Touch:         how many times robot contacted ball
      4. Goal:          large bonus for scoring in the intended goal
    """
    max_dist = sqrt((2 * pitch_half_length) ** 2 + (2 * pitch_half_width) ** 2)

    def fitness_fn(metrics: dict) -> float:
        steps = metrics['steps_survived']
        if steps == 0:
            return 0.0

        scored = metrics.get('goal_scored', None)
        target_goal_side = metrics.get('target_goal_side', 'right')

        # Ball progress toward intended goal
        initial_btg = metrics.get('initial_ball_to_goal', max_dist)
        min_btg = metrics.get('min_ball_to_goal', initial_btg)

        if initial_btg <= 1e-9:
            ball_progress_score = ball_to_goal_weight
        else:
            progress = max(0.0, initial_btg - min_btg)
            normalized_progress = progress / initial_btg
            ball_progress_score = normalized_progress * ball_to_goal_weight

        # Approach
        avg_ball_dist = metrics.get('avg_ball_distance', max_dist)
        approach_score = (1.0 - min(avg_ball_dist, max_dist) / max_dist) * approach_weight

        # Touches
        touches = metrics.get('ball_touches', 0)
        touch_score = min(touches, 20) / 20.0 * touch_bonus

        # Goal bonus only for the correct side
        if scored == target_goal_side:
            goal_step = metrics.get('goal_scored_step', steps)
            speed_multiplier = 1.0 - 0.5 * (goal_step / max_steps)
            goal_score = goal_bonus * speed_multiplier
        else:
            goal_score = 0.0

        # Survival
        if scored == target_goal_side:
            survival = 1.0
        elif scored is not None:
            survival = 0.0   # or a penalty
        else:
            survival = steps / max_steps

        return (ball_progress_score + approach_score + touch_score) * survival + goal_score

    return fitness_fn

# ═══════════════════════════════════════════════════════════
#  3. PENALTY KICK — SPARSE (minimal reward)
#     Thesis stages 2 & 3: curriculum + coevolution
# ═══════════════════════════════════════════════════════════
def make_penalty_sparse(max_steps: int, goal_reward: float = 1.0,
                        time_bonus: bool = True):
    """
    Sparse fitness for penalty kicks. Only rewards scoring in the intended goal.
    """
    def fitness_fn(metrics: dict) -> float:
        scored = metrics.get('goal_scored', None)
        target_goal_side = metrics.get('target_goal_side', 'right')

        if scored != target_goal_side:
            return 0.0

        fitness = goal_reward

        if time_bonus and metrics.get('goal_scored_step') is not None:
            step = metrics['goal_scored_step']
            fitness *= 1.0 - 0.5 * (step / max_steps)

        return fitness

    return fitness_fn

# ═══════════════════════════════════════════════════════════
#  REGISTRY
# ═══════════════════════════════════════════════════════════

def get_fitness_function(name: str, config: dict):
    """
    Get fitness function by name.

    Parameters
    ----------
    name : str
        'floreano'            — obstacle avoidance + coverage
        'penalty_informative' — dense reward for penalty kicks
        'penalty_sparse'      — sparse reward for penalty kicks
    config : dict
        Full configuration dictionary

    Returns
    -------
    callable
        Function that takes metrics dict and returns float fitness
    """
    sim = config['simulation']
    pitch = config['pitch']
    fc = config.get('fitness_params', {})

    if name == 'floreano':
        return make_floreano_fitness(
            max_steps=sim['max_steps'],
            pitch_area=pitch['length'] * pitch['width'],
            cell_size=sim.get('coverage_cell_size', 0.1),
            coverage_weight=sim.get('coverage_weight', 0.3),
        )

    if name == 'penalty_informative':
        return make_penalty_informative(
            max_steps=sim['max_steps'],
            pitch_half_length=pitch['length'] / 2,
            pitch_half_width=pitch['width'] / 2,
            goal_bonus=fc.get('goal_bonus', 10.0),
            touch_bonus=fc.get('touch_bonus', 0.5),
            approach_weight=fc.get('approach_weight', 1.0),
            ball_to_goal_weight=fc.get('ball_to_goal_weight', 2.0),
        )

    if name == 'penalty_sparse':
        return make_penalty_sparse(
            max_steps=sim['max_steps'],
            goal_reward=fc.get('goal_reward', 1.0),
            time_bonus=fc.get('time_bonus', True),
        )

    raise ValueError(
        f"Unknown fitness function: {name!r}. "
        f"Available: 'floreano', 'penalty_informative', 'penalty_sparse'"
    )