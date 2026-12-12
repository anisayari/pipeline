"""Write local PyTorch checkpoints without truncating the last successful run."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def checked_weights(weights):
    if not isinstance(weights, dict):
        raise TypeError("Expected a model state dictionary")
    for name, value in weights.items():
        if (
            isinstance(value, torch.Tensor)
            and (value.is_floating_point() or value.is_complex())
            and not torch.isfinite(value).all().item()
        ):
            raise FloatingPointError(f"Non-finite model state in {name}")
    return weights


def load_weights(source):
    return checked_weights(torch.load(source, map_location="cpu", weights_only=True))


def atomic_save(value, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)
            torch.save(value, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _configuration(config):
    def kind(item):
        cls = type(item)
        return f"{cls.__module__}.{cls.__qualname__}"

    return {
        "model": kind(config.model),
        "optimizer": kind(config.optimizer),
        "scheduler": kind(config.scheduler),
        "loss": kind(config.loss),
        "trainer": config.trainer_cls.__qualname__,
        "batch_size": config.batch_size,
        "workers": config.num_workers,
        "training": (kind(config.train_dataset), len(config.train_dataset)),
        "validation": (kind(config.val_dataset), len(config.val_dataset)),
    }


class TrainingCheckpoint:
    """Optional epoch-boundary state for the CPU classification trainer."""

    def __init__(self, config):
        self.config = config
        self.path = Path(config.model_save_path) / "training.pt"

    def save(self, epoch):
        config = self.config
        state = {
            "version": 1,
            "epoch": epoch,
            "configuration": _configuration(config),
            "model": checked_weights(config.model.state_dict()),
            "optimizer": config.optimizer.state_dict(),
            "scheduler": config.scheduler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
        }
        atomic_save(state, self.path)

    def resume(self):
        config = self.config
        state = torch.load(self.path, weights_only=True, map_location="cpu")
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported training checkpoint")
        if state.get("configuration") != _configuration(config):
            raise ValueError("Checkpoint does not match the training configuration")
        epoch = state.get("epoch")
        if type(epoch) is not int or not 1 <= epoch <= config.epoch_count:
            raise ValueError("Invalid completed epoch for this run")

        config.model.load_state_dict(checked_weights(state["model"]))
        config.optimizer.load_state_dict(state["optimizer"])
        config.scheduler.load_state_dict(state["scheduler"])
        # Restore the sampler and dropout stream after constructing the model.
        torch.set_rng_state(state["cpu_rng"])
        return epoch + 1
