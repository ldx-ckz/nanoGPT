import unittest

import torch

from GPT import GPTConfig, MoE


class MoETests(unittest.TestCase):
    def test_dispatch_matches_all_experts(self):
        torch.manual_seed(1337)
        for ffn, mode in (("moe", "aux"), ("moe-shared", "aux"), ("moe-shared", "bias")):
            m = MoE(GPTConfig(n_embed=48, ffn=ffn, moe_balance=mode))
            x = torch.randn(3, 13, 48, requires_grad=True)
            flat = x.flatten(0, 1)
            scores, ids, weights = m.route(flat)
            torch.testing.assert_close(weights.sum(-1), torch.ones(len(flat)))
            gates = torch.zeros_like(scores).scatter(1, ids, weights)
            expected = sum(expert(flat)*gates[:, i:i+1] for i, expert in enumerate(m.experts))
            if m.shared_expert is not None:
                expected = expected + m.shared_expert(flat)
            out, (loss, counts) = m(x, return_stats=True)
            torch.testing.assert_close(expected, out.flatten(0, 1))
            self.assertTrue((counts.sum(-1) == 13*m.top_k).all())
            self.assertTrue(torch.isfinite(loss))
            params = [x, *m.parameters()]
            reference = torch.autograd.grad(expected.square().sum(), params)
            actual = torch.autograd.grad(out.square().sum(), params)
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)

    def test_bias_controls_selection_only(self):
        m = MoE(GPTConfig(n_embed=24, ffn="moe", moe_balance="bias"))
        m.update_router_bias(torch.tensor([1, 2, 4, 5]), 1.0)
        torch.testing.assert_close(m.router_bias, torch.tensor([1., 1., -1., -1.]))
        self.assertNotIn("router_bias", dict(m.named_parameters()))
        restored = MoE(GPTConfig(n_embed=24, ffn="moe", moe_balance="bias"))
        restored.load_state_dict(m.state_dict())
        restored.eval()
        x = torch.randn(2, 24)
        scores, ids, weights = restored.route(x)
        self.assertTrue((ids < 2).all())
        selected = scores.gather(-1, ids)
        torch.testing.assert_close(weights, selected / selected.sum(-1, keepdim=True))
        restored(x[None])
        torch.testing.assert_close(m.router_bias, restored.router_bias)
