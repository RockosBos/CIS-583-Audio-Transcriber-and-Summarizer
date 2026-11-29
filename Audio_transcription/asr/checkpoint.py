"""Resumable checkpoints that store everything needed to continue training.

`last.pt` is overwritten regularly for resuming; `best.pt` only when the
real validation WER improves. Both record the best WER so far, so a
restarted run can never overwrite a better model with a worse one.
"""

import os
from dataclasses import dataclass

import torch


@dataclass
class TrainingState:
    epoch: int = 0
    # Batches already finished in `epoch`; lets a resumed run skip them.
    batch_in_epoch: int = 0
    global_step: int = 0
    best_wer: float = float("inf")


def save_checkpoint(path: str, components: dict, state: TrainingState, config: dict) -> None:
    """Write atomically so an interrupted save never corrupts the previous file."""
    payload = {
        "state": vars(state).copy(),
        "config": config,
        **{name: obj.state_dict() for name, obj in components.items() if obj is not None},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary_path = path + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(
    path: str, components: dict, map_location: torch.device | str = "cpu"
) -> TrainingState:
    """Restore every component found in the file and return the saved progress."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    for name, obj in components.items():
        if obj is not None and name in payload:
            obj.load_state_dict(payload[name])
    return TrainingState(**payload["state"])


def load_model_weights(path: str, model: torch.nn.Module, map_location="cpu") -> dict:
    """Load only the model weights (for evaluation); returns the stored config."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    return payload.get("config", {})
