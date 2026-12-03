import unittest

import torch

from scale500.models import Model as Original, parameter_count, scatter
from scale500.runner import initialize
from scale500.test_models import toy_batch
from .models import Model


class FollowupTests(unittest.TestCase):
    def setUp(self):
        initialize(42, 2)

    def test_initialization_forward_and_gradient_equivalence(self):
        for mode in ("sender", "sender_rwse"):
            for readout in ("mean", "size_scaled"):
                args = dict(mode=mode, node_dim=3, edge_dim=1, outputs=10, width=12,
                            steps=3, readout=readout)
                initialize(7, 2)
                old = Original(**args)
                initialize(7, 2)
                new = Model(**args)
                for key, value in old.state_dict().items():
                    torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
                x, y = old(toy_batch()), new(toy_batch())
                torch.testing.assert_close(x, y, rtol=0, atol=0)
                x.square().mean().backward(); y.square().mean().backward()
                for (ka, a), (kb, b) in zip(old.named_parameters(), new.named_parameters()):
                    self.assertEqual(ka, kb)
                    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    def test_factorial_isolation_and_first_step(self):
        batch = toy_batch()
        models = {}
        for name, fusion, pooling in (("A", "uniform", "uniform"), ("B", "uniform", "mass"),
                                      ("C", "actual", "uniform"), ("D", "actual", "mass")):
            initialize(17, 2)
            models[name] = Model("sender", 3, 1, 10, 12, steps=4, fusion=fusion, pooling=pooling).eval()
        self.assertEqual(len({parameter_count(m) for m in models.values()}), 1)
        histories = {}
        for name, m in models.items():
            for key, value in m.state_dict().items():
                torch.testing.assert_close(value, models['D'].state_dict()[key], rtol=0, atol=0)
            trace = []
            m.transport(m.atom_encoder(batch[0]), m.bond_encoder(batch[1]), *batch[2:6], history=trace)
            histories[name] = trace
            for _, mass in trace:
                torch.testing.assert_close(scatter(batch[3], mass, 2), torch.ones(2))
        for left, right in (("A", "B"), ("C", "D")):
            for a, b in zip(histories[left], histories[right]):
                for x, y in zip(a, b): torch.testing.assert_close(x, y, rtol=0, atol=0)
        for x, y in zip(histories['A'][0], histories['C'][0]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertFalse(torch.allclose(histories['A'][-1][0], histories['C'][-1][0]))
        for m in models.values():
            m(batch).square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_shared_gine_parameters_and_effective_dropout(self):
        with torch.device('meta'):
            m = Model('shared_gine', 59, 10, 10, 234, dropout=0.)
        self.assertEqual(parameter_count(m), 499875)
        self.assertEqual(len({id(x) for x in m.layers}), 1)
        self.assertEqual(len({id(x) for x in m.layer_norms}), 8)
        m = Model('shared_gine', 3, 1, 10, 12, dropout=0., shared_gine_hidden=24)
        m(toy_batch()).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        m = Model('sender_rwse', 3, 1, 10, 12, reaction_dropout=.1)
        m.eval()
        expected = m(toy_batch())
        m.reaction_dropout = 0.
        torch.testing.assert_close(m(toy_batch()), expected, rtol=0, atol=0)
        m.reaction_dropout = .1
        m.train()
        self.assertFalse(torch.equal(m(toy_batch()), m(toy_batch())))


if __name__ == '__main__':
    unittest.main()
