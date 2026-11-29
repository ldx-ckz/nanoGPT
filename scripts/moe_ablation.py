import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GROUPS = {
    "B-dense": ("dense", "aux"),
    "coarse-v2": ("moe", "aux"),
    "shared-v2": ("moe-shared", "aux"),
    "shared-v3": ("moe-shared", "bias"),
}
TOKENS = 50_000_000
GLOBAL_BATCH = 16_384
STEPS = (TOKENS + GLOBAL_BATCH - 1) // GLOBAL_BATCH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--phase", choices=("train",
                        "val", "test"), default="train")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if args.resume and (args.phase != "train" or args.group is None):
        parser.error("--resume requires --phase train and --group")
    if args.run and args.phase == "train" and sys.platform != "linux":
        parser.error("Run two-GPU NCCL training on Linux")

    data_dir = REPO / "wikitext103"
    env = dict(os.environ, TORCH_COMPILE_DISABLE="1")
    names = [args.group] if args.group else GROUPS

    for name in names:
        ffn, balance = GROUPS[name]
        run_dir = args.output_root.resolve() / name
        checkpoint = run_dir / "checkpoints" / f"model_{STEPS:05d}.pt"

        if args.phase == "train":
            cmd = [
                sys.executable, "-u", "-m", "torch.distributed.run",
                "--standalone", "--nproc_per_node=2", str(REPO / "GPT.py"),
                "--data-dir", str(data_dir), "--output-dir", str(run_dir),
                "--attention", "mha", "--ffn", ffn, "--moe-balance", balance,
                "--moe-balance-weight", "0.003", "--moe-bias-update-rate", "0.001",
                "--n-layers", "12", "--n-head", "12", "--n-embed", "768",
                "--batch-size", "4", "--seq-len", "1024",
                "--total-batch-size", str(GLOBAL_BATCH),
                "--train-tokens", str(TOKENS), "--seed", "1337",
                "--max-lr", "0.0006", "--warmup-steps", "92",
                "--eval-interval", "100", "--val-batches", "20",
                "--checkpoint-interval", "1000",
            ]
            if args.resume:
                cmd += ["--resume", str(args.resume.resolve())]
        else:
            cmd = [
                sys.executable, str(REPO / "evaluate.py"),
                "--checkpoint", str(checkpoint), "--data-dir", str(data_dir),
                "--split", args.phase, "--seq-len", "1024",
                "--device", "cuda:0", "--precision", "fp32",
                "--output", str(run_dir / f"eval_{args.phase}.json"),
            ]

        print(f"\n{name} {args.phase}", flush=True)
        print(shlex.join(cmd), flush=True)
        if not args.run:
            continue

        if args.phase == "train":
            if run_dir.exists() and args.resume is None:
                raise SystemExit(f"Run directory already exists: {run_dir}")
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "console.log"
            print(f"Training log: {log_path}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                subprocess.run(
                    cmd, cwd=REPO, env=env,
                    stdout=log, stderr=subprocess.STDOUT, check=True,
                )
        else:
            subprocess.run(cmd, cwd=REPO, env=env, check=True)


if __name__ == "__main__":
    main()
