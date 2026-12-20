# Datasets, training and KV-cache prediction

Run commands from the repo root in the project Python environment.

## Prepare data

```bash
python wikitext.py
python tinystories.py --workers 4
```

TinyStories source: https://huggingface.co/datasets/roneneldan/TinyStories
The default training subset contains up to 50 million GPT-2 tokens, keeping
whole stories in source order. The last story exceeding the budget is omitted.
`--train-tokens 0` prepares the complete training split. The HF downloader may
cache the full source even when preparing only a subset.

There is no official test split. Official validation stories are deterministically
divided by stripped-text SHA256 parity: even -> val, odd -> test. Exact duplicates
are grouped/deduplicated; exact matches with held-out text are excluded from train.
This is a custom split, not an official TinyStories test benchmark. The resolved
dataset revision, split rule and actual token counts are recorded in manifest.json.

Both datasets use the same GPT-2 BPE, EOT prefix and uint16 .npy shard format.
WikiText files live in `wikitext103/`; TinyStories files in `tinystories/`.

## Train (Linux, two GPUs)

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 GPT.py
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 GPT.py --data-dir tinystories --output-dir runs/tinystories --train-tokens 150000000
```

Training defaults to `--data-dir wikitext103` and `--output-dir runs/wikitext103`.
Set both options as shown above for TinyStories. TinyStories preprocessing's
50M unique-token subset is distinct from the cumulative training token budget:
150M training tokens is roughly three passes; the default 300M is roughly six.
Only train/val are read in training; test is held out.

Training and validation explicitly call:

```python
logits, loss, _ = model(x, y, past_kv=None, use_cache=False)
```

KV-cache is used in autoregressive inference, not across independent training batches.
Optional preflight: `python scripts/check_training.py --dataset tinystory`.

## Predict and measure cache effects

```bash
python predict.py --dataset wikitext --prompt "The history of science" --max-new-tokens 128
python predict.py --dataset tinystory --prompt "Once upon a time," --max-new-tokens 128
```

The script finds the latest checkpoint in the selected dataset's default run
directory. For a custom run, use an explicit checkpoint:

```bash
python predict.py --dataset tinystory --checkpoint runs/tinystories/checkpoints/model_02289.pt --max-new-tokens 128 --repeats 3 --warmup 1
```

Dataset selection is checked against checkpoint metadata where available. The
network weights are determined by the checkpoint; changing --dataset does not
turn one trained model into another. No dataset download is needed for inference.

Both modes run greedy decoding with gradients disabled. Only the final position
enters the vocabulary projection. Generation excludes padded rows above ID 50256.
Prompt and output together must fit the 1,024-token context.

| CLI cache mode | History | Single-token decode |
|---|---|---|
| `static` (default) | Preallocated buffers | MLA absorbs the projections, DSA gathers selected latents |
| `expanded` | Preallocated buffers | Expand compressed K/V, apply a full attention mask for DSA |
| `dynamic` | Concatenate at each step | Expand compressed K/V as in the full forward pass |

Each invocation pairs the selected mode with an uncached run. Warmup and
alternating order reduce startup bias. The command writes `summary.json`,
`steps.jsonl` and `prediction_log.txt` under the run's `prediction/` directory.
Use `--output-dir` to keep runs separate. Timings include greedy selection and
step-level synchronization. TTFT includes prefill. Decode latency averages the
remaining steps. The last generated token has yet to enter the cache.

## Batch benchmark

Run from the repository root with a prepared validation split and a checkpoint.

```bash
python scripts/benchmark.py --checkpoint runs/model.pt --lengths 256 --batches 1 --steps 128 --precision bf16 --output runs/bench.jsonl
python scripts/analyze.py --checkpoint runs/model.pt --output runs/analysis.json
```

The default benchmark sweeps prefix lengths 32, 128, 256, 512 and 896 with
batches 1, 2 and 4. It uses five repeats per mode, FP32 on CPU and both FP32
and BF16 on CUDA. Use `--profile` for an operator table and a Chrome trace
of up to eight generated tokens at the final setting. The `check` field
compares logits for the same validation prefix with full and static-cache
execution. `equal` compares complete greedy generations to the uncached run.
Low-precision rounding can change the winning token when logits are close.

The analysis command measures routing on the first four validation windows
of 1,024 tokens. For DSA it compares the final query's selections with
head-averaged dense attention in each layer. For MoE it reports expert counts,
load variation, entropy and router bias. FFN FLOPs count two operations per
active linear weight per token, including the router.
