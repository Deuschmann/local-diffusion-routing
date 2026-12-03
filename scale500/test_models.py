"""Numerical invariants, legacy equivalence and exact resume checks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import runner
from .data import random_walk_diagonals
from .models import MODES, Model, budget_config, scatter


def toy_batch():
    # Two unequal graphs, with an isolated node in graph 1.
    edges = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]])
    x = torch.arange(18).reshape(6, 3).float()/10
    return (x, torch.ones(6, 1), edges, torch.tensor([0, 0, 0, 1, 1, 1]),
            torch.tensor([3., 3.]), torch.tensor([True, True, True, True, True, False]),
            torch.tensor([[0., 1.]*5, [1., 0.]*5]), torch.ones(6, 20)/10)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        runner.initialize(7, threads=1)

    def test_legacy_sender_equivalence(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"lrgb_peptides"))
        import peptide_models
        batch = toy_batch()
        with patch.multiple(peptide_models, WIDTH=48, QUERY_WIDTH=16, REACTION_WIDTH=96):
            old = peptide_models.PeptideModel("fixed", 3, 1, 10, 8)
            new = Model("sender", 3, 1, 10, 48, dropout=0.)
            new.load_state_dict({k.replace("readout.", "head."): v for k, v in old.state_dict().items()})
            torch.testing.assert_close(new(batch), old(batch[:7]), rtol=1e-6, atol=1e-6)

    def test_mass_and_permutation(self):
        batch = toy_batch()
        permutation = torch.tensor([2, 0, 1, 5, 3, 4])
        inverse = permutation.argsort()
        permuted = (batch[0][permutation], batch[1], inverse[batch[2]], batch[3][permutation],
                    batch[4], batch[5][permutation], batch[6], batch[7][permutation])
        for mode in MODES:
            model = Model(mode, 3, 1, 10, 12, steps=3).eval()
            expected, mass = model(batch, return_mass=True)
            torch.testing.assert_close(model(permuted), expected, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(scatter(batch[3], mass, 2), torch.ones(2))
            if mode == "receiver":
                torch.testing.assert_close(mass, torch.full((6,), 1/3))

    def test_no_cross_graph_attention(self):
        batch = toy_batch()
        changed = list(batch)
        changed[0] = batch[0].clone()
        changed[0][3:] *= 100
        model = Model("gps", 3, 1, 10, 12, steps=2).eval()
        torch.testing.assert_close(model(batch)[0], model(changed)[0], atol=1e-6, rtol=1e-6)

    def test_rwse_analytic(self):
        edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
        pe = random_walk_diagonals((4, edges, 2))
        np.testing.assert_allclose(pe[:, 0], 0)
        np.testing.assert_allclose(pe[:, 1], [.5, 1., .5, 0.])

    def test_budget_and_gradients(self):
        for task, outputs in (("func", 10), ("struct", 11)):
            for mode in MODES:
                config, count = budget_config(mode, 59, 10, outputs)
                self.assertGreaterEqual(count, 475000)
                self.assertLessEqual(count, 500000)
        for mode in MODES:
            model = Model(mode, 3, 1, 10, 12, steps=2)
            model(toy_batch()).square().mean().backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, (mode, name))
                self.assertTrue(torch.isfinite(p.grad).all(), (mode, name))

    def test_exact_cpu_resume_with_dropout(self):
        class FakeGraphs:
            def __init__(self, *args):
                pass
            def __len__(self):
                return 4
            def batch(self, ids, task):
                # One toy two-graph batch per optimizer step in this fixture.
                return toy_batch()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full, resumed = root/"full", root/"resumed"
            full.mkdir(); resumed.mkdir()
            job = dict(model=dict(mode="gine", node_dim=3, edge_dim=1, outputs=10, width=12, steps=2),
                       task="func", seed=3, threads=1, lr=.001, weight_decay=.0001,
                       epochs=2, warmup=0, batch_size=2, microbatch=2, clip_grad=5., cache=str(root))
            original_save = runner.tensor_save
            class SimulatedInterruption(Exception):
                pass
            def save_and_interrupt(path, value):
                original_save(path, value)
                if path.name == "latest.pt" and len(value["history"]) == 1:
                    raise SimulatedInterruption()
            with patch.object(runner, "verify_job", return_value={}), patch.object(runner, "Graphs", FakeGraphs):
                runner.train(job, full, torch.device("cpu"))
                with patch.object(runner, "tensor_save", side_effect=save_and_interrupt):
                    with self.assertRaises(SimulatedInterruption):
                        runner.train(job, resumed, torch.device("cpu"))
                runner.train(job, resumed, torch.device("cpu"))
            a = torch.load(full/"latest.pt", weights_only=False)
            b = torch.load(resumed/"latest.pt", weights_only=False)
            for key in a["model"]:
                torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
            self.assertEqual([r["validation"] for r in a["history"]], [r["validation"] for r in b["history"]])


if __name__ == "__main__":
    unittest.main()
