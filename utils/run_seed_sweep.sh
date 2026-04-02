#!/usr/bin/env bash
set -euo pipefail

# Run this from the project root.
# Example:
#   bash utils/run_seed_sweep.sh 0 7
# which runs seed_0 through seed_7.

START_SEED="${1:-0}"
END_SEED="${2:-7}"
CONFIG_ROOT="config/experiments/generated"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="main/main.py"

if [[ ! -f "$ENTRYPOINT" ]]; then
  echo "Could not find $ENTRYPOINT. Run this script from the project root." >&2
  exit 1
fi

run_config() {
  local config_path="$1"
  echo "============================================================"
  echo "Running: $config_path"
  echo "============================================================"
  "$PYTHON_BIN" "$ENTRYPOINT" --config "$config_path"
}

for seed in $(seq "$START_SEED" "$END_SEED"); do
  SEED_DIR="$CONFIG_ROOT/seed_${seed}"

  if [[ ! -d "$SEED_DIR" ]]; then
    echo "Missing generated config folder: $SEED_DIR" >&2
    echo "Run: python utils/make_seed_sweep.py --overwrite" >&2
    exit 1
  fi

  run_config "$SEED_DIR/A_random_sparse.yaml"

  run_config "$SEED_DIR/B1_reward_dense.yaml"
  run_config "$SEED_DIR/B2_reward_sparse_seeded.yaml"

  run_config "$SEED_DIR/C1_scenario_canonical_sparse.yaml"
  run_config "$SEED_DIR/C2_scenario_narrow_sparse.yaml"
  run_config "$SEED_DIR/C3_scenario_medium_sparse.yaml"
  run_config "$SEED_DIR/C4_scenario_final_sparse.yaml"

  run_config "$SEED_DIR/D1_combined_canonical_dense.yaml"
  run_config "$SEED_DIR/D2_combined_narrow_dense.yaml"
  run_config "$SEED_DIR/D3_combined_medium_sparse.yaml"
  run_config "$SEED_DIR/D4_combined_final_sparse.yaml"
done
