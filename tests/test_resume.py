import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import GPT


class ResumeTests(unittest.TestCase):
    @patch.dict(os.environ, TORCH_COMPILE_DISABLE="1", RANK="-1")
    @patch("torch.cuda.is_available", return_value=False)
    def test_resume(self, _):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val"):
                np.save(root / f"data_{split}_0.npy", np.arange(65, dtype=np.uint16))
            (root / "manifest.json").write_text("{}")
            for ffn, mode in (("dense", "aux"), ("moe", "aux"), ("moe-shared", "bias")):
                run = root / ffn
                args = ["GPT.py", "--data-dir", folder, "--output-dir", str(run),
                        "--ffn", ffn, "--moe-balance", mode, "--max-steps", "3",
                        "--n-layers", "1", "--n-embed", "24", "--n-head", "2",
                        "--batch-size", "1", "--seq-len", "8", "--total-batch-size", "16",
                        "--checkpoint-interval", "1", "--val-batches", "1", "--save-best"]
                path = run / "checkpoints"
                with patch.object(sys, "argv", args):
                    GPT.main()
                final = path / "model_00003.pt"
                original = torch.load(final, weights_only=True)
                with patch.object(sys, "argv", args + ["--resume", str(path / "model_00001.pt"), "--keep-last", "2"]):
                    GPT.main()
                resumed = torch.load(final, weights_only=True)
                for key in ("model", "optimizer", "train_position", "rng_states"):
                    torch.testing.assert_close(original[key], resumed[key], rtol=0, atol=0)
                self.assertEqual(len(list(path.glob("model_*.pt"))), 2)
                rows = [json.loads(s) for s in (run / "log/metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["completed_steps"] for r in rows], [1, 2, 3])
                best = torch.load(path / "best.pt", weights_only=True)
                self.assertEqual(best["val_loss"], min(r["val_loss"] for r in rows if "val_loss" in r))
                self.assertNotIn("optimizer", best)
