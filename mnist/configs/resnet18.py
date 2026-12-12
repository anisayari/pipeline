from torch import nn

from pipeline.models.classification import ClassificationModuleLinear
from pipeline.models.image_classification import Resnet18Model

from .base import ConfigMNISTBase


def build_model():
    return nn.Sequential(
        Resnet18Model(input_channels=1),
        ClassificationModuleLinear(Resnet18Model.NUM_FEATURES, 10)
    )


class Config(ConfigMNISTBase):
    def __init__(self):
        super().__init__(model=build_model())
