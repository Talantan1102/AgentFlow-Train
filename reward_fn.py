"""
AgentFlow reward function adapter for verl GRPO training.

This module wraps AgentFlowReward into verl's `compute_score` interface.

verl loads this via config:
    custom_reward_function:
        path: /path/to/AgentFlow-Train/reward_fn.py
        name: compute_score
"""

import os
import sys
import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Ensure AgentFlow is importable
AGENTFLOW_ROOT = os.environ.get(
    "AGENTFLOW_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "AgentFlow"),
)
if os.path.isdir(AGENTFLOW_ROOT) and AGENTFLOW_ROOT not in sys.path:
    sys.path.insert(0, AGENTFLOW_ROOT)

# Lazy-init singleton to avoid re-creating sandbox connections per call
_reward_instance = None


def _get_reward_instance():
    global _reward_instance
    if _reward_instance is not None:
        return _reward_instance

    from training.reward import AgentFlowReward

    _reward_instance = AgentFlowReward(
        sandbox_server_url=os.environ.get("SANDBOX_SERVER_URL", "http://127.0.0.1:18890"),
        sandbox_config_path=os.environ.get("SANDBOX_CONFIG_PATH", None),
        resource_types=os.environ.get("RESOURCE_TYPES", "unified_finance").split(","),
        llm_model=os.environ.get("REWARD_LLM_MODEL", ""),
        llm_api_key=os.environ.get("REWARD_LLM_API_KEY", ""),
        llm_base_url=os.environ.get("REWARD_LLM_BASE_URL", ""),
        max_turns=int(os.environ.get("REWARD_MAX_TURNS", "15")),
    )
    return _reward_instance


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict[str, Any]:
    """
    verl-compatible reward function.

    Args:
        data_source: Dataset identifier (e.g., "agentflow").
        solution_str: Model-generated response (decoded text).
        ground_truth: Expected answer from dataset.
        extra_info: Dict with AgentFlow-specific fields:
            - tags: seed tags (verifiable, verification_method, etc.)
            - question: original question text
            - trajectory_id: source trajectory ID

    Returns:
        Dict with "score" key (float in [0, 1]) and optional metadata.
    """
    extra_info = extra_info or {}
    tags = extra_info.get("tags", {})

    metadata = {"tags": tags}

    reward_fn = _get_reward_instance()

    try:
        reward = reward_fn._compute_single(solution_str, metadata)
    except Exception as e:
        logger.warning(f"Reward computation failed: {e}")
        reward = 0.0

    return {
        "score": reward,
        "data_source": data_source,
        "ground_truth_answer": ground_truth,
    }
