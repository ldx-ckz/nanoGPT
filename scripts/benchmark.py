import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GPT import load_tokens
from predict import generate, load_checkpoint_model


@torch.inference_mode()
def compare(model, tokens, bf16):
    cache = model.static_cache(tokens.size(1))
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
        full = model(tokens, last_only=True)[0]
        model(tokens[:, :-1], past_kv=cache, use_cache=True, last_only=True)
        cached = model(tokens[:, -1:], past_kv=cache, use_cache=True)[0]
    limit = min(50257, full.size(-1))
    a, b = [p[:, 0, :limit].float() for p in (full, cached)]
    def margin(p):
        return -p.topk(2).values.diff().max().item()
    return dict(max_abs=(a-b).abs().max().item(), mean_abs=(a-b).abs().mean().item(),
                same_top1=torch.equal(a.argmax(-1), b.argmax(-1)),
                full_margin=margin(a), cached_margin=margin(b))


def measure(model, prompt, steps, precision, repeats, warmup):
    modes = ["none", "dynamic", "static"]
    if model.config.attention in ("mla", "dsa"):
        modes.insert(2, "expanded")
    samples = {m: [] for m in modes}
    for i in range(-warmup, repeats):
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            row = generate(model, prompt, steps, mode != "none", precision, mode)
            if i >= 0:
                samples[mode].append(row)
    baseline = samples["none"][0]["token_ids"]
    for mode, rows in samples.items():
        fields = ("ttft_ms", "decode_ms_per_token", "tokens_per_second", "logical_cache_bytes",
                  "reserved_cache_bytes", "peak_allocated_bytes")
        stats = {k: median(r[k] for r in rows) for k in fields if rows[0][k] is not None}
        yield dict(mode=mode, equal=all(r["token_ids"] == baseline for r in rows), **stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("wikitext103"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 256, 512, 896])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--precision", nargs="+", choices=["fp32", "bf16"], default=["fp32", "bf16"])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = load_checkpoint_model(state, device)
    del state
    if min(args.lengths) < 2 or min(args.batches) < 1 or args.steps < 2 or args.repeats < 1 or args.warmup < 0:
        parser.error("Require positive batches/repeats, nonnegative warmup and at least two tokens per phase")
    if max(args.lengths) + args.steps > model.config.block_size:
        parser.error("Prompt and generation exceed context length")
    tokens = torch.cat([load_tokens(p) for p in sorted(args.data_dir.glob("*_val_*.npy"))])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if device.type == "cpu" and "fp32" not in args.precision:
        parser.error("CPU benchmarking requires fp32")
    with args.output.open("w", encoding="utf-8") as file:
        for precision in (args.precision if device.type == "cuda" else ["fp32"]):
            for length in args.lengths:
                for batch in args.batches:
                    x = tokens[:batch*length].view(batch, length).to(device)
                    check = compare(model, x, precision == "bf16")
                    for row in measure(model, x, args.steps, precision, args.repeats, args.warmup):
                        row.update(attention=model.config.attention, precision=precision, prompt=length,
                                   batch=batch, steps=args.steps, repeats=args.repeats, check=check,
                                   gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                                   torch=torch.__version__)
                        print(json.dumps(row), file=file, flush=True)
    if args.profile:
        with torch.profiler.profile(record_shapes=True, profile_memory=True) as prof:
            generate(model, x, min(args.steps, 8), True, precision)
        prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
        key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
        print(prof.key_averages().table(sort_by=key, row_limit=15))


if __name__ == "__main__":
    main()
