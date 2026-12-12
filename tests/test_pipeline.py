import sys
import types
import unittest
from unittest.mock import patch

from pipeline.metrics.accuracy import MetricsCalculatorAccuracy
from pipeline.utils import load_config


class PipelineTests(unittest.TestCase):
    def test_config_loaded_from_module(self):
        class Config:
            pass

        module = types.ModuleType("example")
        with patch.dict(sys.modules, example=module):
            with self.assertRaisesRegex(TypeError, "Config class"):
                load_config("example")
            module.Config = Config
            self.assertIsInstance(load_config("example"), Config)

    def test_multiclass_logits_weight_uneven_batches_by_samples(self):
        accuracy = MetricsCalculatorAccuracy()
        accuracy.add([[2, 3, 0], [1, 5, 6]], [1, 0])
        accuracy.add([[-5, -4, -7]], [[1]])
        self.assertAlmostEqual(accuracy.calculate()["accuracy"], 2 / 3)
        accuracy.zero_cache()
        with self.assertRaisesRegex(ValueError, "without samples"):
            accuracy.calculate()

    def test_binary_and_multilabel_thresholds(self):
        accuracy = MetricsCalculatorAccuracy(border=0.7)
        accuracy.add([[0.7], [0.6]], [1, 0])
        self.assertEqual(accuracy.calculate()["accuracy"], 1)
        accuracy.zero_cache()
        accuracy.add([[0.9, 0.3], [0.8, 0.9]], [[1, 0], [0, 1]])
        self.assertEqual(accuracy.calculate()["accuracy"], 0.5)

    def test_wrong_shapes_do_not_broadcast(self):
        accuracy = MetricsCalculatorAccuracy()
        with self.assertRaises(ValueError):
            accuracy.add([[2, 1], [1, 3]], [1])
        with self.assertRaises(ValueError):
            accuracy.add([0.6, 0.7], [[0, 1], [1, 0]])
