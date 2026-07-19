#!/usr/bin/env python3
"""ZCHPC GPU vs CPU HuggingFace benchmark.

Loads a real HuggingFace text-generation model and times greedy generation
on CPU and (when available) on GPU (cuda), then reports the speedup.

Configure via environment variables:
  MODEL     HuggingFace model id            (default: gpt2)
  HF_TOKEN  token for gated/private models  (optional)
  PROMPT    input prompt                    (default: a sample sentence)
  TOKENS    number of new tokens to gen     (default: 64)
  RUNS      timed runs per device           (default: 3)

Run:  python benchmark.py
"""

import os
import time


def getenv_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"[warn] {name}={raw!r} is not an integer, using {default}")
        return default


def main():
    # Imports are inside main() so the file compiles/parses even where torch
    # and transformers are not installed (e.g. a CPU-only dev laptop).
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.environ.get("MODEL", "gpt2")
    hf_token = os.environ.get("HF_TOKEN") or None
    prompt = os.environ.get(
        "PROMPT",
        "The future of high performance computing in Africa is",
    )
    new_tokens = getenv_int("TOKENS", 64)
    runs = getenv_int("RUNS", 3)

    cuda_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_available else 0

    print("=" * 70)
    print("ZCHPC GPU vs CPU HuggingFace benchmark")
    print("=" * 70)
    print(f"Model            : {model_id}")
    print(f"HF token         : {'set' if hf_token else 'not set'}")
    print(f"Prompt           : {prompt!r}")
    print(f"New tokens/run   : {new_tokens}")
    print(f"Timed runs       : {runs}")
    print(f"torch version    : {torch.__version__}")
    print(f"CUDA available   : {cuda_available}")
    print(f"GPUs visible     : {device_count}")
    if cuda_available:
        for i in range(device_count):
            print(f"  cuda:{i}        : {torch.cuda.get_device_name(i)}")
    print("-" * 70)

    # Load tokenizer + model once. token=... is only understood by recent
    # transformers; fall back to use_auth_token for older releases.
    print("Loading tokenizer and model (downloaded once, then cached)...")
    tok_kwargs = {}
    model_kwargs = {}
    if hf_token:
        tok_kwargs["token"] = hf_token
        model_kwargs["token"] = hf_token

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    except TypeError:
        tok_kwargs.pop("token", None)
        if hf_token:
            tok_kwargs["use_auth_token"] = hf_token
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except TypeError:
        model_kwargs.pop("token", None)
        if hf_token:
            model_kwargs["use_auth_token"] = hf_token
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    model.eval()

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_kwargs = dict(
        max_new_tokens=new_tokens,
        do_sample=False,  # greedy decode -> deterministic, fair timing
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )

    def time_device(device_str):
        """Return (avg_seconds, tokens_per_sec) for generation on device_str."""
        device = torch.device(device_str)
        model.to(device)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        is_cuda = device.type == "cuda"

        with torch.no_grad():
            # Warmup (compiles kernels / allocates caches). Not timed.
            model.generate(**inputs, **gen_kwargs)
            if is_cuda:
                torch.cuda.synchronize()

            timings = []
            for _ in range(runs):
                if is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                out = model.generate(**inputs, **gen_kwargs)
                if is_cuda:
                    torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)

        avg = sum(timings) / len(timings)
        generated = out.shape[-1] - inputs["input_ids"].shape[-1]
        tokens_per_sec = generated / avg if avg > 0 else float("nan")
        return avg, tokens_per_sec

    results = {}

    print("Benchmarking CPU...")
    results["CPU"] = time_device("cpu")

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Benchmarking GPU (cuda:0 = {gpu_name})...")
        results["GPU"] = time_device("cuda:0")
    else:
        gpu_name = "-"

    # Report table
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    header = f"{'Device':<8}{'Name':<26}{'Avg latency (s)':>16}{'Tokens/sec':>14}"
    print(header)
    print("-" * len(header))
    print(
        f"{'CPU':<8}{'CPU':<26}{results['CPU'][0]:>16.4f}{results['CPU'][1]:>14.2f}"
    )
    if "GPU" in results:
        name_short = (gpu_name[:24] + "..") if len(gpu_name) > 26 else gpu_name
        print(
            f"{'GPU':<8}{name_short:<26}{results['GPU'][0]:>16.4f}{results['GPU'][1]:>14.2f}"
        )
    print("-" * len(header))

    if "GPU" in results:
        cpu_avg = results["CPU"][0]
        gpu_avg = results["GPU"][0]
        if gpu_avg > 0:
            speedup = cpu_avg / gpu_avg
            faster = "faster" if speedup >= 1 else "slower"
            print()
            print(f"GPU ({gpu_name}) is {speedup:.1f}x {faster} than CPU.")
            print(
                f"Throughput: {results['GPU'][1]:.1f} tok/s on GPU "
                f"vs {results['CPU'][1]:.1f} tok/s on CPU."
            )
        print(f"GPUs visible to this instance: {device_count}")
    else:
        print()
        print("No CUDA GPU detected -- CPU-only result shown above.")
        print(
            "Run this on a ZCHPC GPU instance to see the GPU column and the "
            "GPU-vs-CPU speedup."
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
