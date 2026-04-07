"""
Convert AgentFlow synthesized data to verl training parquet format.

Input: AgentFlow pipeline outputs (synthesized_qa.jsonl + trajectories.jsonl)
Output: verl-compatible parquet with fields: data_source, prompt, reward_model, extra_info

Usage:
    python data_preprocess.py \
        --qa_file ../AgentFlow/results/synthesized_qa.jsonl \
        --traj_file ../AgentFlow/results/trajectories.jsonl \
        --output_dir data/
"""

import json
import argparse
import os
from pathlib import Path

import datasets


SYSTEM_PROMPT = (
    "你是一个金融研究助手，可以使用工具来分析股票、行业和财务数据。"
    "请逐步思考并使用合适的工具来回答问题。"
    "当你需要使用工具时，请使用 <tool_call>{\"name\": \"tool.name\", \"arguments\": {...}}</tool_call> 格式。"
)


def load_jsonl(path: str) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def convert(qa_file: str, traj_file: str) -> list[dict]:
    """Convert AgentFlow outputs to verl data format."""
    qa_list = load_jsonl(qa_file)
    traj_dict = {}
    for traj in load_jsonl(traj_file):
        traj_dict[traj["trajectory_id"]] = traj

    verl_items = []
    for qa in qa_list:
        traj_id = qa["trajectory_id"]
        traj = traj_dict.get(traj_id)
        if not traj:
            continue

        tags = traj.get("tags", {})
        seed_content = traj.get("seed_data", "")

        # Build prompt in verl's chat format
        user_content = f"请回答以下问题：{qa['question']}"
        if seed_content:
            user_content += f"\n\n背景：{seed_content}"

        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        # Count tool calls in trajectory
        tool_calls = [
            n for n in traj.get("nodes", [])
            if n.get("action", {}).get("tool_name")
        ]

        item = {
            "data_source": "agentflow",
            "prompt": prompt,
            "ability": "tool_calling",
            "reward_model": {
                "style": "rule",
                "ground_truth": qa["answer"],
            },
            "extra_info": {
                "question": qa["question"],
                "answer": qa["answer"],
                "trajectory_id": traj_id,
                "source_id": traj.get("source_id", ""),
                "tags": tags,
                "depth": traj.get("total_depth", 0),
                "tool_call_count": len(tool_calls),
            },
        }

        verl_items.append(item)

    return verl_items


def main():
    parser = argparse.ArgumentParser(description="AgentFlow -> verl parquet")
    parser.add_argument("--qa_file", required=True, help="Path to synthesized_qa.jsonl")
    parser.add_argument("--traj_file", required=True, help="Path to trajectories.jsonl")
    parser.add_argument("--output_dir", default="data/", help="Output directory for parquet files")
    parser.add_argument("--train_ratio", type=float, default=0.95, help="Train/val split ratio")
    args = parser.parse_args()

    print(f"Loading QA: {args.qa_file}")
    print(f"Loading trajectories: {args.traj_file}")

    verl_items = convert(args.qa_file, args.traj_file)
    print(f"Converted {len(verl_items)} items")

    if not verl_items:
        print("No data to save.")
        return

    # Create HuggingFace dataset and split
    ds = datasets.Dataset.from_list(verl_items)

    split_idx = int(len(ds) * args.train_ratio)
    train_ds = ds.select(range(split_idx))
    val_ds = ds.select(range(split_idx, len(ds)))

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.parquet")
    val_path = os.path.join(args.output_dir, "val.parquet")

    train_ds.to_parquet(train_path)
    val_ds.to_parquet(val_path)

    print(f"Saved {len(train_ds)} train / {len(val_ds)} val samples")
    print(f"  Train: {train_path}")
    print(f"  Val:   {val_path}")

    # Print a sample
    sample = verl_items[0]
    print(f"\n--- Sample ---")
    print(f"  data_source: {sample['data_source']}")
    print(f"  prompt roles: {[m['role'] for m in sample['prompt']]}")
    print(f"  ground_truth: {sample['reward_model']['ground_truth'][:100]}...")
    print(f"  tags: {sample['extra_info'].get('tags', {})}")


if __name__ == "__main__":
    main()
