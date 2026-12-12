from operator import index

import torch
from torch.utils import data


class EmptyDataset(data.Dataset):
    def __len__(self):
        return 0

    def __getitem__(self, item):
        raise IndexError("Empty dataset")


class DatasetComposer(data.Dataset):
    def __init__(self, datasets):
        self._datasets = tuple(datasets)
        if not self._datasets:
            raise ValueError("Provide at least one dataset")
        self._dataset_length = len(self._datasets[0])
        if any(len(dataset) != self._dataset_length for dataset in self._datasets):
            raise ValueError("Datasets must have the same number of samples")

    def __len__(self):
        return self._dataset_length

    def __getitem__(self, item):
        return tuple(dataset[item] for dataset in self._datasets)


def _integer(value):
    # Boolean masks and negative indices have a different meaning in PyTorch.
    if isinstance(value, bool) or getattr(value, "dtype", None) == torch.bool:
        raise ValueError("Expected a class number, not a boolean")
    try:
        return index(value)
    except TypeError as error:
        raise ValueError("Expected a single integer class number") from error


class _TargetsDataset(data.Dataset):
    def __init__(self, targets, class_count):
        self._targets = targets
        self._class_count = _integer(class_count)
        if self._class_count < 1:
            raise ValueError("Class count must be positive")

    def __len__(self):
        return len(self._targets)

    def _encode(self, labels):
        result = torch.zeros(self._class_count, dtype=torch.float32)
        for label in labels:
            position = _integer(label)
            if not 0 <= position < self._class_count:
                raise ValueError("Class number out of range")
            result[position] = 1
        return result


class OneHotTargetsDataset(_TargetsDataset):
    def __getitem__(self, item):
        return self._encode((self._targets[item],))


class MultiLabelTargetsDataset(_TargetsDataset):
    def __getitem__(self, item):
        return self._encode(self._targets[item])
