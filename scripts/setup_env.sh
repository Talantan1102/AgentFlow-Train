#!/usr/bin/env bash
# Environment setup for AgentFlow GRPO training
#
# Usage:
#   bash scripts/setup_env.sh
#
# This script installs:
#   1. verl (from local clone)
#   2. AgentFlow (editable install for reward module)
#   3. Additional dependencies

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
AGENTFLOW_DIR="${AGENTFLOW_ROOT:-$(dirname "$PROJECT_DIR")/AgentFlow}"

echo "=============================================="
echo "AgentFlow-Train Environment Setup"
echo "=============================================="
echo "Project:    $PROJECT_DIR"
echo "AgentFlow:  $AGENTFLOW_DIR"
echo "verl:       $PROJECT_DIR/verl"
echo "=============================================="

# 1. Install verl
echo ""
echo "[1/3] Installing verl..."
if [ -d "$PROJECT_DIR/verl" ]; then
    pip install -e "$PROJECT_DIR/verl"
else
    echo "ERROR: verl not found. Run: git clone https://github.com/volcengine/verl.git"
    exit 1
fi

# 2. Install AgentFlow (for reward module)
echo ""
echo "[2/3] Installing AgentFlow..."
if [ -d "$AGENTFLOW_DIR" ]; then
    pip install -e "$AGENTFLOW_DIR"
else
    echo "WARNING: AgentFlow not found at $AGENTFLOW_DIR"
    echo "Set AGENTFLOW_ROOT env var or ensure it's at the expected location."
    echo "Reward function will not work without AgentFlow."
fi

# 3. Additional dependencies
echo ""
echo "[3/3] Installing additional dependencies..."
pip install datasets pyarrow wandb

echo ""
echo "=============================================="
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Prepare data:  python data_preprocess.py --qa_file ... --traj_file ..."
echo "  2. Start sandbox:  cd $AGENTFLOW_DIR && ./start_sandbox_server.sh --config ..."
echo "  3. Train (8B):     bash scripts/run_qwen3_8b_agentflow.sh"
echo "  4. Train (30B):    bash scripts/run_qwen3moe_30b_agentflow.sh"
echo "=============================================="
