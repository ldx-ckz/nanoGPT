import unittest

import torch

from GPT import GPT, GPTConfig
from kv_cache import stable_topk


class AttentionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_static_cache_and_absorption(self):
        torch.manual_seed(1337)
        x = torch.randint(64, (2, 17))
        for mode in ("gpt2", "mha", "mla", "dsa"):
            model = GPT(GPTConfig(block_size=18, vocab_size=64, n_embed=48, n_layers=2,
                                  n_head=3, attention=mode, mla_kv_rank=8, mla_rope_dim=4,
                                  dsa_topk=4)).eval()
            full = model(x)[0]
            changed = x.clone()
            changed[:, 9:] = 0
            torch.testing.assert_close(full[:, :9], model(changed)[0][:, :9])
            for absorb in (False, True):
                cache = model.static_cache(17, absorb)
                outputs = []
                for chunk in x.split([2, 1, 1, 1, 5, 1, 5, 1], dim=1):
                    out, _, cache = model(chunk, past_kv=cache, use_cache=True)
                    outputs.append(out)
                    pointers = [v.data_ptr() for layer in cache for v in layer]
                    if len(outputs) == 1:
                        first = pointers
                    self.assertEqual(first, pointers)
                torch.testing.assert_close(torch.cat(outputs, 1), full, atol=1e-6, rtol=1e-5)
                with self.assertRaises(ValueError):
                    model(x[:, :1], past_kv=cache, use_cache=True)

    def test_topk_ties_and_indexer_gradients(self):
        scores = torch.randint(4, (12, 64)).float()
        for k in (1, 4, 32, 64):
            expected = scores.argsort(dim=-1, descending=True, stable=True)[:, :k]
            torch.testing.assert_close(stable_topk(scores, k).sort().values, expected.sort().values)
        model = GPT(GPTConfig(block_size=12, vocab_size=64, n_embed=48, n_layers=1,
                              n_head=3, attention="dsa", mla_kv_rank=8, mla_rope_dim=4, dsa_topk=4))
        for sparse in (False, True):
            model.zero_grad()
            aux = model(torch.randint(64, (2, 12)), dsa_sparse=sparse, return_aux_loss=True)[3]
            aux.backward()
            grad = model.transformer.h[0].attn.indexer.q_proj.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
