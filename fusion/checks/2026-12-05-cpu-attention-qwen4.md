# Check: attention on the CPU for Qwen4, its drift from plain llama.cpp

The change, on `main` since 2026-12-05 as commits `8a4375c` and `7cae378`: with the KV cache in host memory (`-nkvo`) and flash attention on, a one-token batch's attention in Qwen4's sparse layers, and its indexer's reads of the cache, run on the CPU instead of the GPU.
This check asks whether the change moves the model's output more than an ordinary change of placement does.

## 1. What was compared

- The base: plain llama.cpp at b12980, commit `a4e5552`, the KV cache in host memory.
- The change: the same commit with the patch, the KV cache in host memory.
- For scale: plain llama.cpp with the KV cache on the GPU, the drift an ordinary change of placement causes.

## 2. Conditions

- Model: unsloth's `Qwen4-35B-A3B-GGUF`, the `UD-Q6_K_XL` file.
- Text: wikitext-2-raw's `wiki.test.raw`, 2 chunks of 8,192 tokens, the second half of each scored, 8,192 tokens in all: past 2,048 cells the indexer keeps only its best blocks, so the scored half exercises the sparse path.
- One token a batch, `-ub 1`, so every token takes the path a generated token takes.
- Flash attention on; the KV cache `q8_0` for K and V; every layer on the GPU but the experts of all 40 layers, on the CPU by `-ncmoe 40`.
- A CUDA build for compute capability 8.9; a CPU with AVX-512, 6 threads, 12 for batches.
- The run was made with the patch before its gate, `8a4375c` alone; the gate, `7cae378`, pins exactly the same nodes for Qwen4, since every attention layer of Qwen4 takes the sparse path.

The base, from plain llama.cpp:

```sh
llama-perplexity -m Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf -f wiki.test.raw -c 8192 --chunks 2 -b 512 -ub 1 -ngl 99 -ncmoe 40 -lm mmap -fit off -fa on -ctk q8_0 -ctv q8_0 -t 6 -tb 12 -nkvo --kl-divergence-base base.bin
```

The change, from the patched build, and the scale, from plain llama.cpp without `-nkvo`: the same command with `--kl-divergence` added.

## 3. Results

| Against the base | Mean KL | Median KL | Same top token | Perplexity ratio |
|---|---|---|---|---|
| The change, the cache in host memory | 0.0169 +/- 0.0005 | 0.0051 | 94.91 +/- 0.24 % | 1.0036 +/- 0.0025 |
| Plain, the cache on the GPU | 0.0177 +/- 0.0005 | 0.0056 | 95.03 +/- 0.24 % | 0.9989 +/- 0.0027 |

The base's perplexity: 5.2522 +/- 0.1406.

## 4. Verdict

The change drifts from plain llama.cpp no more than moving the cache from host memory to the GPU does: both at a mean KL of about 0.017, with the same top token about 95 % of the time, and neither moves perplexity beyond its error.

## 5. Not covered

- Speed: this check measures accuracy alone.
- Other models: the change is gated to Qwen4's sparse attention, so they keep llama.cpp's own path.
