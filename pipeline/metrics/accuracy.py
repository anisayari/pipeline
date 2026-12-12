import numpy as np

from .base import MetricsCalculatorBase


def _as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class MetricsCalculatorAccuracy(MetricsCalculatorBase):
    """Stream binary, multiclass or exact-match multilabel accuracy."""

    def __init__(self, border=0.5):
        self._border = border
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
            predicted = scores.argmax(axis=1)
        elif labels.ndim in (1, 2) and labels.shape == scores.shape:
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
