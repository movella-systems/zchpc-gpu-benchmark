# ZCHPC GPU vs CPU HuggingFace Benchmark

A single Python script that loads a **real HuggingFace model** and times text
generation on **CPU** and on **GPU (CUDA)**, then reports the GPU-vs-CPU
speedup and throughput (tokens/sec). Use it to prove that a ZCHPC GPU instance
actually accelerates your workload before you commit to a bigger rental.

No simulation, no mock numbers. It downloads the model weights, runs greedy
decoding under `torch.no_grad()`, uses a warmup pass and
`torch.cuda.synchronize()` so the GPU timings are honest, and prints a clean
comparison table.

## What it measures

- Average latency per generation run, on CPU and GPU.
- Tokens/sec throughput on each device.
- The speedup, e.g. `GPU (Tesla V100S-PCIE-32GB) is 8.3x faster than CPU.`
- Number of GPUs visible (`torch.cuda.device_count()`), so you can compare
  single-GPU vs multi-GPU / multi-node instances.

If no CUDA GPU is present it still runs on CPU and prints a note, so the script
never crashes on a CPU-only box.

## Run it on a ZCHPC GPU instance

SSH into your ZCHPC instance, then:

```bash
git clone https://github.com/movella-systems/zchpc-gpu-benchmark.git
cd zchpc-gpu-benchmark

# ZCHPC PyTorch instances already have torch; installing the rest is enough:
pip install transformers accelerate
# (or, on a bare instance, install everything:)
# pip install -r requirements.txt

python benchmark.py
```

By default it benchmarks `gpt2` with a 64-token generation, 3 timed runs per
device.

## Test a real API key / gated model

Gated models (Llama, Gemma, etc.) require a HuggingFace access token. Create one
at <https://huggingface.co/settings/tokens>, accept the model's license on its
HuggingFace page, then:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
export MODEL=meta-llama/Llama-3.2-1B
python benchmark.py
```

The token is passed straight to `from_pretrained(..., token=...)`. Any other
public model works without a token, e.g. `export MODEL=distilgpt2` or
`export MODEL=EleutherAI/gpt-neo-125m`.

## Compare instance sizes and nodes

The tokens/sec number is what you compare across rentals:

- Run it unchanged on a **32 GB** V100S instance and again on a **64 GB**
  instance and compare `Tokens/sec` on the GPU row.
- Bump the model up (`MODEL=gpt2-large`, `MODEL=meta-llama/Llama-3.2-3B`) on
  larger instances that have the VRAM to hold it, and watch how throughput
  and the speedup scale.
- On a **multi-GPU / multi-node** rental, `GPUs visible` shows how many CUDA
  devices the instance exposes, so you know the box is provisioned as ordered.
- Increase the work per run with `export TOKENS=256` for a heavier, more
  GPU-favorable test.

## Configuration

All configuration is via environment variables:

| Variable   | Default                                          | Meaning                              |
|------------|--------------------------------------------------|--------------------------------------|
| `MODEL`    | `gpt2`                                            | HuggingFace model id                 |
| `HF_TOKEN` | _(unset)_                                         | token for gated/private models       |
| `PROMPT`   | `The future of high performance computing in Africa is` | input prompt                  |
| `TOKENS`   | `64`                                              | new tokens generated per run         |
| `RUNS`     | `3`                                               | timed runs per device                |

## Sample output

```
======================================================================
ZCHPC GPU vs CPU HuggingFace benchmark
======================================================================
Model            : gpt2
HF token         : not set
Prompt           : 'The future of high performance computing in Africa is'
New tokens/run   : 64
Timed runs       : 3
torch version    : 2.3.1+cu121
CUDA available   : True
GPUs visible     : 1
  cuda:0        : Tesla V100S-PCIE-32GB
----------------------------------------------------------------------
Loading tokenizer and model (downloaded once, then cached)...
Benchmarking CPU...
Benchmarking GPU (cuda:0 = Tesla V100S-PCIE-32GB)...

======================================================================
RESULTS
======================================================================
Device  Name                       Avg latency (s)    Tokens/sec
------------------------------------------------------------------
CPU     CPU                                 3.9120         16.36
GPU     Tesla V100S-PCIE-32GB               0.4710        135.88
------------------------------------------------------------------

GPU (Tesla V100S-PCIE-32GB) is 8.3x faster than CPU.
Throughput: 135.9 tok/s on GPU vs 16.4 tok/s on CPU.
GPUs visible to this instance: 1
======================================================================
```

Numbers vary by model, instance size, and load; the table above is
illustrative.
