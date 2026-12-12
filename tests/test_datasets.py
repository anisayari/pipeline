import unittest

import torch

from pipeline.datasets.base import (
    DatasetComposer,
    MultiLabelTargetsDataset,
    OneHotTargetsDataset,
)
from pipeline.metrics.accuracy import MetricsCalculatorAccuracy


class DatasetTests(unittest.TestCase):
    def test_bad_labels_cannot_become_valid_classes(self):
        for label in (-1, 3, 0.5, True, torch.tensor(False), torch.tensor([1, 2])):
            with self.subTest(label=label), self.assertRaises(ValueError):
                OneHotTargetsDataset([label], 3)[0]
            with self.subTest(label=label), self.assertRaises(ValueError):
                MultiLabelTargetsDataset([[0, label]], 3)[0]

    def test_valid_tensor_labels_and_duplicates(self):
        self.assertEqual(OneHotTargetsDataset(torch.tensor([2]), 3)[0].tolist(), [0, 0, 1])
        self.assertEqual(MultiLabelTargetsDataset([[0, 2, 0]], 3)[0].tolist(), [1, 0, 1])
        self.assertEqual(MultiLabelTargetsDataset([[]], 3)[0].tolist(), [0, 0, 0])

    def test_dataset_lengths_and_class_counts_are_checked(self):
        for datasets in ([], [[0, 1], [1]]):
            with self.subTest(datasets=datasets), self.assertRaises(ValueError):
                DatasetComposer(datasets)
        for count in (False, 0, -1, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                OneHotTargetsDataset([1], count)
        self.assertEqual(DatasetComposer([[0, 1], [1, 2]])[1], (1, 2))

    def test_bfloat16_class_scores_match_reference_predictions(self):
        accuracy = MetricsCalculatorAccuracy()
        scores = torch.tensor([[2.5, 3.5], [0.5, 0.1]], dtype=torch.bfloat16)
        accuracy.add(scores, torch.tensor([1, 0]))
        self.assertEqual(accuracy.calculate(), {"accuracy": 1.0})
