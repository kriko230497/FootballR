"""
Replay a controller from any results directory.

Two modes:
  1. Saved trajectory (default): loads trajectory.npy from the directory
  2. Live simulation (--seed): runs the weights on a specific seed

Usage:
    python replay.py --dir results/stage2                  # replay saved trajectory
    python replay.py --dir results/stage3 --seed 5         # live run, seed 5
    python replay.py --dir results/stage3 --seed 1042 --speed 2.0
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.config_loader import load_config
from utils.visualization import animate_trajectory
from core.simulator import Simulator


def main():
    parser = argparse.ArgumentParser(description='Replay controller from a results directory.')
    parser.add_argument('--dir', type=str, default='results',
                        help='Results directory (default: results/)')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Config file (default: config/config.yaml)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Run live simulation with this seed (omit to use saved trajectory)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Playback speed multiplier (default: 1.0)')
    args = parser.parse_args()

    config = load_config(args.config)

    if args.seed is not None:
        # ── Live simulation mode ──
        weights_path = os.path.join(args.dir, 'best_weights.npy')
        if not os.path.exists(weights_path):
            print(f"Error: {weights_path} not found.")
            sys.exit(1)

        weights = np.load(weights_path)
        print(f"Config:  {args.config}")
        print(f"Weights: {weights_path}")
        print(f"Seed:    {args.seed}")

        simulator = Simulator(config)
        metrics = simulator.run(weights, random_seed=args.seed)

        trajectory = simulator.get_trajectory()
        ball_trajectory = simulator.get_ball_trajectory() or None
        goal_scored = simulator.goal_scored

        print(f"Steps:   {metrics['steps_survived']}")
        if 'ball_touches' in metrics:
            print(f"Touches: {metrics['ball_touches']}")
        if goal_scored:
            target = metrics.get('target_goal_side', '?')
            if goal_scored == target:
                print(f"Result:  GOAL! ({goal_scored} side)")
            else:
                print(f"Result:  OWN GOAL ({goal_scored} side, target was {target})")
        else:
            print(f"Result:  No goal")

    else:
        # ── Saved trajectory mode ──
        traj_path = os.path.join(args.dir, 'trajectory.npy')
        if not os.path.exists(traj_path):
            print(f"Error: {traj_path} not found.")
            sys.exit(1)

        trajectory = np.load(traj_path).tolist()

        ball_path = os.path.join(args.dir, 'ball_trajectory.npy')
        ball_trajectory = np.load(ball_path).tolist() if os.path.exists(ball_path) else None

        goal_scored = None  # not stored in saved files

        print(f"Config:     {args.config}")
        print(f"Trajectory: {traj_path}")

    print(f"Frames:  {len(trajectory)}")
    if ball_trajectory:
        print(f"Ball:    {len(ball_trajectory)} frames")
    print(f"Speed:   {args.speed}x")

    animate_trajectory(trajectory, config,
                       ball_trajectory=ball_trajectory,
                       goal_scored=goal_scored,
                       playback_speed=args.speed)


if __name__ == "__main__":
    main()