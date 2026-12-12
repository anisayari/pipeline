import argparse
import os
from pathlib import Path

from torch.utils.data import DataLoader

from pipeline.checkpoint import TrainingCheckpoint, atomic_save, checked_weights
from pipeline.logger import setup_logger
from pipeline.utils import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path")
    parser.add_argument("--epochs", type=int, help="Total number of epochs, including any restored epochs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", action="store_true", help="Save training.pt after each epoch")
    mode.add_argument("--resume", action="store_true", help="Continue from training.pt")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    config = load_config(args.config_path)
    if args.epochs is not None:
        config.epoch_count = args.epochs
    train(config, checkpoint=args.checkpoint, resume=args.resume)


def train(config, *, checkpoint=False, resume=False):
    if checkpoint and resume:
        raise ValueError("Select either checkpoint or resume")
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

    if checkpoint or resume:
        progress = TrainingCheckpoint(config)
        start = progress.resume() if resume else 1
        trainer.run(start_epoch=start, on_epoch_end=progress.save)
    else:
        trainer.run()
    atomic_save(checked_weights(model.state_dict()), Path(model_save_path) / "weights.pt")


if __name__ == "__main__":
    main()
