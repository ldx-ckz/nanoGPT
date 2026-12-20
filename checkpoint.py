import argparse
from dataclasses import asdict
import os
from pathlib import Path

import torch


def atomic_save(state, path):
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def inference_state(model, args, manifest, step, loss):
    return dict(model=model.state_dict(), config=asdict(model.config), training_config=vars(args),
                manifest_sha256=manifest, completed_steps=step, trained_tokens=step*args.total_batch_size,
                val_loss=loss)


def prune_checkpoints(directory, keep, completed):
    paths = [p for p in directory.glob("model_*.pt")
             if p.stem[6:].isdigit() and int(p.stem[6:]) <= completed]
    for path in sorted(paths, key=lambda p: int(p.stem[6:]))[:-keep]:
        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    for key in ("optimizer", "rng_states", "cpu_rng_state", "cuda_rng_state"):
        state.pop(key, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(state, args.output)
