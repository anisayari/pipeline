from torch import nn
from torchvision.models import resnet18

from .base import FeatureExtractorModuleBase


class Resnet18Model(FeatureExtractorModuleBase):
    NUM_FEATURES = 512

    def __init__(self, input_channels=3):
        super().__init__(num_features=self.NUM_FEATURES)
        self.backbone = resnet18(weights=None)
        if input_channels != 3:
            # Preserve detail on small inputs, e.g. 28x28 grayscale MNIST.
            self.backbone.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1, bias=False)
            self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        return self.backbone(x)
