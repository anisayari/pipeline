import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader

from pipeline.logger import setup_logger
from pipeline.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path")
    args = parser.parse_args()

    train(load_config(args.config_path))


def train(config):
    train_data_loader = DataLoader(
        config.train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers)

    val_data_loader = DataLoader(
        config.val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers)

    model = config.model

    model_save_path = config.model_save_path
    os.makedirs(model_save_path, exist_ok=True)

    logger_path = os.path.join(model_save_path, "log.txt")

    setup_logger(out_file=logger_path)

    trainer = config.trainer_cls(
        model=model,
        train_data_loader=train_data_loader,
        val_data_loader=val_data_loader,
        epoch_count=config.epoch_count,
        optimizer=config.optimizer,
        scheduler=config.scheduler,
        loss_calculator=config.loss,
        metric_calculator=config.metrics_calculator,
        print_frequency=config.print_frequency
    )

    trainer.run()
    # Keep a previous run usable if the new checkpoint cannot be written.
    with NamedTemporaryFile(dir=model_save_path, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(model.state_dict(), temporary)
        temporary.replace(Path(model_save_path) / "weights.pt")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
