import os

import torch
from torch import nn, optim
from torch.utils.data import random_split
from torchvision import datasets, transforms

from pipeline.config_base import ConfigBase
from pipeline.metrics.accuracy import MetricsCalculatorAccuracy
from pipeline.schedulers.reduce_on_plateau import SchedulerWrapperLossOnPlateau


def mnist_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


class ConfigMNISTBase(ConfigBase):
    def __init__(self, model):
        root = os.getenv("MNIST_ROOT", "data")
        data = datasets.MNIST(root, train=True, transform=mnist_transform())
        # Leave the official test set untouched while tuning the model.
        validation_size = max(1, len(data) // 10)
        train, validation = random_split(
            data, [len(data) - validation_size, validation_size],
            generator=torch.Generator().manual_seed(42)
        )
        optimizer = optim.Adam(model.parameters())
        super().__init__(
            model=model,
            train_dataset=train,
            val_dataset=validation,
            optimizer=optimizer,
            scheduler=SchedulerWrapperLossOnPlateau(optimizer),
            loss=nn.CrossEntropyLoss(),
            metrics_calculator=MetricsCalculatorAccuracy(),
            batch_size=32,
            model_save_path="runs/mnist-resnet18",
            num_workers=0
        )
