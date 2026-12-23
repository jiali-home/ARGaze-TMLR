import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slowfast/utils"))
import argaze_protocol as p


class Protocol(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[[[1., .009]]]], [[[[1., .009]]]]])
        self.y = torch.tensor([[[[1., 0.]]], [[[1., 0.]]]])
        self.labels = torch.zeros(2, 1, 3)

    def test_frozen_even_when_test_oracle_differs(self):
        val = p.HeatmapF1(p.GRID)
        val.update(self.x, self.y, self.labels, "ego4dgaze")
        tau = val.result()[-1]
        self.assertEqual(tau, .01)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tau.json"
            key = dict(checkpoint="abc", endpoint=False)
            p.save_calibration(path, key, tau, val.count)
            for split in ["test", "test_ood_site"]:
                test = p.HeatmapF1(p.operating_points(split, path, key))
                test.update(self.x, torch.ones_like(self.y), self.labels, "ego4dgaze")
                self.assertAlmostEqual(test.result()[0], 2/3, places=5)
                self.assertEqual(test.result()[-1], tau)
            with self.assertRaises(ValueError):
                p.operating_points("test", path, dict(key, endpoint=True))
            with self.assertRaises(FileExistsError):
                p.save_calibration(path, key, .0, 2)

    def test_batch_invariance(self):
        self.y[0].fill_(1)
        together = p.HeatmapF1(p.GRID)
        together.update(self.x, self.y, self.labels, "ego4dgaze")
        apart = p.HeatmapF1(p.GRID)
        for i in range(2):
            apart.update(self.x[i:i+1], self.y[i:i+1], self.labels[i:i+1], "ego4dgaze")
        self.assertEqual(together.result(), apart.result())
        self.assertLess(apart.result()[0], .9)

    def test_invalid(self):
        meter = p.HeatmapF1(p.GRID)
        meter.update(self.x, self.y, self.labels, "egteagaze")
        with self.assertRaises(ValueError):
            meter.result()

    def test_history(self):
        cfg = NS(MODEL=NS(HEATMAP_BIAS_SOURCE_MODE="ss"),
                 TRAIN=NS(SS_PROB_START=0., SS_PROB_END=.3, SS_PROB_RAMP_EPOCHS=10))
        self.assertEqual([p.training_history(cfg, i) for i in [0, 5, 10, 20]], [0, .15, .3, .3])
        for mode, expected in (("gt",0.), ("pred",1.)):
            cfg.MODEL.HEATMAP_BIAS_SOURCE_MODE = mode
            self.assertEqual(p.training_history(cfg, 3), expected)

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "split"
            file.write_text("video/clip\n")
            cfg = NS(TRAIN=NS(DATASET="ego4dgaze"), TEST=NS(DATASET="ego4dgaze"),
                     DATA=NS(PATH_TO_DATA_DIR=file, PATH_TO_VAL_DIR=file, PATH_TO_TEST_DIR=file))
            with self.assertRaisesRegex(ValueError, "overlap"):
                p.validate_splits(cfg)
