from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import evaluate
from GPT import GPT, GPTConfig


class EvaluationTests(unittest.TestCase):
    def test_token_weighted_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokens = torch.arange(12)
            np.save(root / "x.npy", tokens.numpy())
            info = dict(dataset="tiny", revision="1", tokenizer="tiny",
                        splits={"val": dict(files=["x.npy"], tokens=12)})
            (root / "manifest.json").write_text(json.dumps(info))
            model = GPT(GPTConfig(n_layers=1, n_embed=16, n_head=2, block_size=8, vocab_size=16))
            torch.save(dict(config=asdict(model.config), model=model.state_dict()), root / "model.pt")
            argv = ["evaluate.py", "--device", "cpu", "--seq-len", "8", "--data-dir", temp,
                    "--checkpoint", str(root / "model.pt"), "--output", str(root / "eval.json")]
            with patch.object(sys, "argv", argv):
                evaluate.main()
            logits = torch.cat([model(t[None])[0][0] for t in tokens[:-1].split(8)])
            ce = F.cross_entropy(logits, tokens[1:]).item()
            result = json.loads((root / "eval.json").read_text())
            self.assertEqual(result["evaluated_tokens"], 11)
            self.assertAlmostEqual(result["cross_entropy"], ce, places=5)
            self.assertAlmostEqual(result["perplexity"], math.exp(ce), places=4)
