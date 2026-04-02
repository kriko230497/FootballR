# main.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from multiprocessing import Pool, cpu_count
from utils.config_loader import load_config
from core.simulator import Simulator
from core.neural_network import NeuralNetworkController
from evolution.evolutionary_algorithm import (
    EvolutionConfig,
    EvolutionaryAlgorithm,
    DifferentialEvolution
)
from evolution.fitness_functions import get_fitness_function
from utils.visualization import plot_results, plot_trajectory, animate_trajectory


# ────────────────────────────────────────────────────────────
#  Parallel worker (module-level for pickling)
# ────────────────────────────────────────────────────────────

_worker_sim = None
_worker_fitness_fn = None
_worker_num_trials = None
_worker_l2_lambda = None
_worker_seed_offset = None


def _init_worker(config):
    """Called once per worker process — creates its own Simulator."""
    global _worker_sim, _worker_fitness_fn, _worker_num_trials, _worker_l2_lambda, _worker_seed_offset
    _worker_sim = Simulator(config)
    _worker_fitness_fn = get_fitness_function(config['simulation']['fitness_function'], config)
    _worker_num_trials = config['simulation']['num_trials']
    _worker_l2_lambda = config.get('evolution', {}).get('l2_lambda', 0.0)
    _worker_seed_offset = config['simulation'].get('trial_seed_offset', 0)


def _evaluate_single(weights):
    """Evaluate one individual — runs in a worker process."""
    total = 0.0
    for i in range(_worker_num_trials):
        metrics = _worker_sim.run(weights, random_seed=_worker_seed_offset + i)
        total += _worker_fitness_fn(metrics)
    avg = total / _worker_num_trials
    l2 = float(np.mean(weights * weights))
    return avg - _worker_l2_lambda * l2


def main():
    # Support --config CLI argument
    config_path = 'config/config.yaml'
    batch_mode = '--batch' in sys.argv
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == '--config' and i < len(sys.argv):
            config_path = sys.argv[i + 1]
        elif arg.startswith('--config='):
            config_path = arg.split('=', 1)[1]

    config = load_config(config_path)
    print(f"Config: {config_path}")
    np.random.seed(config['simulation'].get('global_seed', 0))

    # Results directory (configurable per stage)
    results_dir = config.get('results_dir', 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Parallel config
    num_workers = config.get('evolution', {}).get('num_workers', 1)
    use_parallel = num_workers > 1

    if use_parallel:
        if num_workers == -1:
            num_workers = cpu_count()
        print(f"Parallel mode: {num_workers} workers")
        pool = Pool(processes=num_workers, initializer=_init_worker, initargs=(config,))
    else:
        pool = None

    # Parallel: use module-level _evaluate_single (closures can't be pickled)
    # Sequential: use closure from create_fitness_evaluator
    simulator = Simulator(config)
    if use_parallel:
        fitness_func = _evaluate_single
    else:
        fitness_func = create_fitness_evaluator(simulator, config)

    num_weights = NeuralNetworkController(config).get_num_weights()

    ea_config = EvolutionConfig(
        population_size=config['evolution']['population_size'],
        num_generations=config['evolution']['num_generations'],
        mutation_rate=config['evolution']['mutation_rate'],
        mutation_scale=config['evolution']['mutation_scale'],
        crossover_rate=config['evolution']['crossover_rate'],
        bounds=tuple(config['evolution']['weight_bounds']),
        elitism=config['evolution']['elitism'],
        tournament_size=config['evolution']['tournament_size'],
        immigrant_frac=config['evolution']['immigrant_frac'],
        crossover_type=config['evolution'].get('crossover_type', 'uniform')
    )

    # Choose algorithm
    if config['evolution']['algorithm'] == 'differential':
        ea = DifferentialEvolution(ea_config, F=config['evolution']['de_f'])
    else:
        ea = EvolutionaryAlgorithm(ea_config)

    # ── Seeding from previous stage ──
    seed_config = None
    seeding = config.get('seeding', {})
    if seeding.get('enabled', False):
        weights_path = seeding['weights_path']
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Seed weights not found: {weights_path}")

        loaded = np.load(weights_path)
        print(f"Seeding from: {weights_path}  (shape: {loaded.shape})")

        seed_config = {
            'weights': loaded,
            'seed_fraction': seeding.get('seed_fraction', 0.7),
            'num_elite_copies': seeding.get('num_elite_copies', 2),
            'seed_mutation_scale': seeding.get('seed_mutation_scale', 0.2),
        }

    print("Starting evolution...")
    result = ea.run(fitness_func, num_weights, verbose=True, pool=pool,
                    seed_config=seed_config)

    if pool is not None:
        pool.close()
        pool.join()

    save_results(result, ea, results_dir, config, config_path)
    plot_results(result, show=(not batch_mode), save_dir=results_dir)

    # Validate on unseen scenarios (train/test split)
    validate_best(simulator, result.best_weights, config, results_dir=results_dir)

    if not batch_mode:
        animate_best(simulator, result.best_weights, config, results_dir=results_dir)
    else:
        # Save trajectory data without showing animation
        replay_seed = config['simulation'].get('replay_seed',
                          config['simulation'].get('trial_seed_offset', 0))
        metrics = simulator.run(result.best_weights, random_seed=replay_seed)
        trajectory = simulator.get_trajectory()
        ball_trajectory = simulator.get_ball_trajectory()
        goal_scored = simulator.goal_scored
        np.save(os.path.join(results_dir, 'trajectory.npy'), np.array(trajectory))
        if ball_trajectory:
            np.save(os.path.join(results_dir, 'ball_trajectory.npy'), np.array(ball_trajectory))
        plot_trajectory(trajectory, config,
                        save_path=os.path.join(results_dir, 'trajectory_plot.png'),
                        ball_trajectory=ball_trajectory,
                        goal_scored=goal_scored)
        print(f"Batch mode: trajectory saved, animation skipped")

    print(f"\nBest training fitness: {result.best_fitness:.2f}")
    print("Done!")


def create_fitness_evaluator(simulator: Simulator, config: dict):
    """
    Create a fitness evaluator that averages over multiple trials with L2 regularization.
    
    Uses fixed seeds [offset, offset+1, ..., offset+num_trials-1] for all generations.
    This ensures fair comparison across generations and stable convergence curves.
    Generalization is tested separately via validate_best().
    """
    fitness_fn = get_fitness_function(config['simulation']['fitness_function'], config)
    num_trials = config['simulation']['num_trials']
    seed_offset = config['simulation'].get('trial_seed_offset', 0)
    l2_lambda = config.get('evolution', {}).get('l2_lambda', 1e-3)

    def evaluate(weights: np.ndarray) -> float:
        total_fitness = 0.0
        for i in range(num_trials):
            metrics = simulator.run(weights, random_seed=seed_offset + i)
            total_fitness += fitness_fn(metrics)

        avg = total_fitness / num_trials

        # L2 penalty to prevent weight saturation
        l2 = float(np.mean(weights * weights))
        return avg - l2_lambda * l2

    return evaluate


def save_results(result, ea, results_dir='results', config=None, config_path=None):
    """Save best weights, top-N weights, fitness history, and config."""
    import shutil
    os.makedirs(results_dir, exist_ok=True)
    np.save(os.path.join(results_dir, 'best_weights.npy'), result.best_weights)
    np.save(os.path.join(results_dir, 'fitness_history.npy'), result.fitness_history)

    # Save top N individuals for richer seeding in next stage
    top_n = 10
    if ea.population is not None and ea.fitness_values is not None:
        top_indices = np.argsort(ea.fitness_values)[-top_n:][::-1]
        top_weights = ea.population[top_indices]
        np.save(os.path.join(results_dir, 'top_weights.npy'), top_weights)
        print(f"  Top {top_n} individuals saved to {results_dir}/top_weights.npy")

    # Save a copy of the config used for this run
    if config_path is not None and os.path.exists(config_path):
        dest = os.path.join(results_dir, 'config.yaml')
        shutil.copy2(config_path, dest)
        print(f"  Config saved to {dest}")

    print(f"Results saved to {results_dir}/")


def validate_best(simulator: Simulator, weights: np.ndarray, config: dict,
                  num_validation_trials: int = 50, seed_offset: int = 1000,
                  results_dir: str = 'results'):
    """
    Test the best controller on unseen scenarios.

    Training seeds match what evolution used: [trial_seed_offset, ..., trial_seed_offset + num_trials - 1]
    Validation seeds are separate: [seed_offset, ..., seed_offset + num_validation_trials - 1]
    """
    fitness_fn = get_fitness_function(config['simulation']['fitness_function'], config)
    num_training_trials = config['simulation']['num_trials']
    train_seed_offset = config['simulation'].get('trial_seed_offset', 0)

    train_start = train_seed_offset
    train_end = train_seed_offset + num_training_trials - 1

    # Training fitness (same seeds as evolution)
    train_scores = []
    for i in range(num_training_trials):
        metrics = simulator.run(weights, random_seed=train_seed_offset + i)
        train_scores.append(fitness_fn(metrics))

    # Validation fitness (unseen seeds)
    val_scores = []
    goals_scored = 0
    for i in range(num_validation_trials):
        seed = seed_offset + i
        metrics = simulator.run(weights, random_seed=seed)
        val_scores.append(fitness_fn(metrics))
        
        if metrics.get('goal_scored') == metrics.get('target_goal_side'):
            goals_scored += 1
            
    train_mean = np.mean(train_scores)
    train_std = np.std(train_scores)
    val_mean = np.mean(val_scores)
    val_std = np.std(val_scores)

    # Build summary lines
    lines = []
    lines.append('=' * 60)
    lines.append(f'  Validation: testing on {num_validation_trials} unseen scenarios')
    lines.append(f'  Training seeds: [{train_start}..{train_end}]')
    lines.append(f'  Validation seeds: [{seed_offset}..{seed_offset + num_validation_trials - 1}]')
    lines.append('=' * 60)
    lines.append('')
    lines.append(f'  Training fitness:   {train_mean:.3f} ± {train_std:.3f}  (n={num_training_trials})')
    lines.append(f'  Validation fitness: {val_mean:.3f} ± {val_std:.3f}  (n={num_validation_trials})')

    if num_validation_trials > 0:
        lines.append(f'  Goals scored:       {goals_scored}/{num_validation_trials} ({goals_scored/num_validation_trials*100:.0f}%)')

    if train_mean > 0:
        drop = (train_mean - val_mean) / train_mean * 100
        if drop > 20:
            lines.append(f'\n  WARNING: Validation {drop:.0f}% lower than training → likely overfitting')
        elif drop > 5:
            lines.append(f'\n  Note: Validation {drop:.0f}% lower than training → mild overfitting')
        else:
            lines.append(f'\n  Good generalization (validation within {abs(drop):.0f}% of training)')

    lines.append('=' * 60)

    # Print to terminal
    print('\n' + '\n'.join(lines))

    # Save to file
    summary_path = os.path.join(results_dir, 'validation_summary.txt')
    with open(summary_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"Validation summary saved to {summary_path}")

    # Save raw scores
    np.save(os.path.join(results_dir, 'validation_scores.npy'), np.array(val_scores))
    print(f"Validation scores saved to {results_dir}/validation_scores.npy")


def animate_best(simulator: Simulator, weights: np.ndarray, config: dict,
                 results_dir: str = 'results'):
    """Run the best solution, save trajectory, and visualize."""
    # Replay seed: configurable, defaults to first training seed
    replay_seed = config['simulation'].get('replay_seed',
                      config['simulation'].get('trial_seed_offset', 0))

    metrics = simulator.run(weights, random_seed=replay_seed)
    print(f"Replaying seed {replay_seed}")
    trajectory = simulator.get_trajectory()
    ball_trajectory = simulator.get_ball_trajectory()
    goal_scored = simulator.goal_scored

    # Save trajectories
    np.save(os.path.join(results_dir, 'trajectory.npy'), np.array(trajectory))
    if ball_trajectory:
        np.save(os.path.join(results_dir, 'ball_trajectory.npy'), np.array(ball_trajectory))
    print(f"Trajectory saved to {results_dir}/")

    # Log result
    if goal_scored:
        print(f"  Best robot scored a GOAL ({goal_scored} side)!")
    else:
        print(f"  No goal scored. Ball touches: {metrics.get('ball_touches', 0)}, "
              f"Min ball-to-goal: {metrics.get('min_ball_to_goal', 'N/A'):.3f}")

    # Static plot
    plot_trajectory(trajectory, config,
                    save_path=os.path.join(results_dir, 'trajectory_plot.png'),
                    ball_trajectory=ball_trajectory,
                    goal_scored=goal_scored)

    # Animation
    try:
        animate_trajectory(trajectory, config, playback_speed=1.0,
                           ball_trajectory=ball_trajectory,
                           goal_scored=goal_scored)
    except Exception as e:
        print(f"Animation skipped (no display?): {e}")


if __name__ == "__main__":
    main()