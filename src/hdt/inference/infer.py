"""Prefix-only HDT inference. A JSON request can contain items, history and inter_return.

History is an ordered list of completed sessions. Each has its full observed
items and the inter_return available *before* that session. The top-level
inter_return is the value after history, before any item of the current session.
With data.reward_embeddings set to the fixed reward vectors, the returns
can be reconstructed from history. A plain list represents a first session.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from hdt.config import load_config
from hdt.datasets.rewards import compute_inter_returns
from hdt.training.common import build_model, get_device, resolve_path


def parse_request(value: str) -> dict:
    text = value.strip()
    if not text.startswith(("[", "{")):
        try:
            path = Path(text)
            if path.is_file():
                text = path.read_text(encoding="utf-8").strip()
        except OSError:
            # A long comma-delimited prefix can exceed the file name limit.
            pass
    if text.startswith("{"):
        request = json.loads(text)
        if "items" not in request or set(request) - {"items", "history", "inter_return"}:
            raise ValueError("Expected items and optional history and inter_return")
        return request
    values = json.loads(text) if text.startswith("[") else text.replace(",", " ").split()
    return {"items": [int(x) for x in values]}


def parse_items(value: str) -> list[int]:
    return parse_request(value)["items"]


def pad_or_trim(items: Sequence[int], state_size: int, pad_item: int) -> list[int]:
    if not items or any(not isinstance(i, int) or not 0 <= i < pad_item for i in items):
        raise ValueError("Supply a non-empty prefix of item indices from the catalog")
    values = list(items)[-state_size:]
    return values + [pad_item] * (state_size - len(values))


@torch.inference_mode()
def recommend(model, items, *, history=(), inter_return=None, reward_embeddings=None):
    """Replay completed sessions once. The current prefix never updates its own prior."""
    model.eval()
    previous = model.init_hidden(1)

    def prefix(values):
        padded = pad_or_trim(values, model.state_size, model.item_num)
        return torch.tensor([padded], dtype=torch.long, device=previous.device)

    states = prefix(items)
    if model.mode != "multi_objective":
        if history or inter_return is not None:
            raise ValueError("Session replay requires multi_objective mode")
        # Preserve each ablation's head. The last action is unknown at inference.
        hidden = previous.unsqueeze(1)
        mask = previous.new_zeros((1, 1))
        actions = torch.cat((states[:, 1:], torch.full_like(states[:, :1], model.item_num)), 1)
        output = model(states, actions, hidden, hidden, mask, mask, torch.zeros_like(states).float())
        logits = output[2] if model.mode == "single_objective" else output[0]
        return logits[-1]

    returns = [2.0] + [None] * len(history)
    if reward_embeddings is not None:
        returns = compute_inter_returns(
            [session["items"] for session in history], reward_embeddings, model.state_size
        )

    def reward(value, index):
        value = returns[index] if value is None else value
        if value is None or not math.isfinite(value):
            raise ValueError("Provide inter_return from completed sessions or fixed reward embeddings")
        return previous.new_tensor([[value]])

    for index, session in enumerate(history):
        observed = session["items"]
        if len(observed) < 2 or not 0 <= observed[-1] < model.item_num:
            raise ValueError("A completed session must contain a state and its final item")
        # The last observed item was the final action in the training replay.
        inputs = prefix(observed[:-1])
        before = reward(session.get("inter_return"), index)
        previous = model.encode(inputs, previous, before)[-1]

    current = reward(inter_return, len(history))
    return model.scores(states, previous, current)[0]


def infer(config_path: str, checkpoint: str, items: Sequence[int], top_k: int,
          *, history=(), inter_return=None) -> dict:
    if not checkpoint:
        raise ValueError("A trained HDT checkpoint is required")
    config = load_config(config_path)
    device = get_device(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "config" in state and "model" in state["config"]:
        # Input and return scales are part of the trained model but have no weights.
        config["model"] = state["config"]["model"]
    model = build_model(config, device=device)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    del state
    if not 0 < top_k <= model.item_num:
        raise ValueError("top_k must be between one and the catalog size")
    data = config.get("data", {})
    embeddings = None
    if history and data.get("reward_embeddings"):
        path = resolve_path(data["reward_embeddings"], resolve_path(data["root"]))
        embeddings = np.load(path, mmap_mode="r", allow_pickle=False)
    scores = recommend(model, items, history=history, inter_return=inter_return, reward_embeddings=embeddings)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite recommendation scores")
    top = scores.topk(top_k)
    return {
        "items": list(items),
        "top_k": [{"item_id": int(idx), "score": float(score)} for score, idx in zip(top.values, top.indices)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("CONFIG", "configs/train.yaml"))
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT"), required=not os.getenv("CHECKPOINT"))
    parser.add_argument("--input", default=os.environ.get("INPUT"), required=not os.getenv("INPUT"),
                        help="Item list, JSON request with completed sessions, or a file.")
    parser.add_argument("--top-k", type=int, default=os.environ.get("TOP_K", 10))
    args = parser.parse_args()
    result = infer(args.config, args.checkpoint, top_k=args.top_k, **parse_request(args.input))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
