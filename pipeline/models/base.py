import torch
from torch import nn

from pipeline.checkpoint import atomic_save, checked_weights, load_weights


class ModelBase(nn.Module):
    def save(self, filename):
        weights = checked_weights(self.state_dict())
        if hasattr(filename, "write"):
            torch.save(weights, filename)
        else:
            atomic_save(weights, filename)

    def load(self, filename):
        self.load_state_dict(load_weights(filename))


class FeatureExtractorModuleBase(ModelBase):
    def __init__(self, num_features):
        super().__init__()
        self._num_features = num_features

    def get_num_features(self):
        return self._num_features


class ClassificationModuleBase(ModelBase):
    def __init__(self, num_features):
        super().__init__()
        self._num_features = num_features

    def get_num_features(self):
        return self._num_features
