import numpy as np

from .base import MetricsCalculatorBase


def _as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        # NumPy cannot directly represent torch.bfloat16.
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError("Accuracy requires finite real values")
    return array


class MetricsCalculatorAccuracy(MetricsCalculatorBase):
    """Stream binary, multiclass or exact-match multilabel accuracy."""

    def __init__(self, border=0.5):
        threshold = _as_array(border)
        if threshold.ndim != 0:
            raise ValueError("The classification threshold must be a scalar")
        self._border = threshold.item()
        self.zero_cache()

    def zero_cache(self):
        self._correct = 0
        self._total = 0

    def add(self, y_predicted, y_true):
        scores = _as_array(y_predicted)
        labels = _as_array(y_true)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores[:, 0]

        if labels.ndim == 1 and scores.ndim == 2 and scores.shape[1] > 1:
            # CrossEntropyLoss takes class logits and integer targets.
            if (labels < 0).any() or (labels >= scores.shape[1]).any() or (labels != np.floor(labels)).any():
                raise ValueError("Expected integer class indices in range")
            predicted = scores.argmax(axis=1)
        elif labels.ndim in (1, 2) and labels.shape == scores.shape:
            if labels.ndim == 2 and labels.shape[1] == 0:
                raise ValueError("Expected at least one class")
            if not ((labels == 0) | (labels == 1)).all():
                raise ValueError("Binary and multilabel targets must be zero or one")
            predicted = scores >= self._border
        else:
            raise ValueError("Expected class scores and compatible targets")
        if predicted.shape != labels.shape:
            raise ValueError("Predictions and targets must have the same batch size")

        matches = predicted == labels
        if matches.ndim == 2:
            matches = matches.all(axis=1)
        self._correct += int(np.count_nonzero(matches))
        self._total += len(matches)

    def calculate(self):
        if not self._total:
            raise ValueError("Cannot calculate accuracy without samples")
        return {"accuracy": self._correct / self._total}
