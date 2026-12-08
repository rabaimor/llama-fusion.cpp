# Check: MoE-aware op offload, its drift from plain llama.cpp and its speed

The change, on `main` since 2026-12-08: `GGML_OP_OFFLOAD_MOE_AWARE=1` makes the CUDA backend count an expert matmul's batch as the tokens each expert gets on average, tokens x experts used per token / experts held, instead of all the batch's tokens, before it decides whether to copy the expert weights held in host memory to the GPU. Off by default.
This check asks whether it changes the model's output, and what it does to speed at two batch sizes.

## 1. What was compared

- Plain llama.cpp at b12980, commit `a4e5552`, the base.
- This fork with the switch on, built from `main`'s tree with the change.
- For the switch's own effect: plain llama.cpp with `--no-op-offload`, which keeps every host-held weight's matmul on the CPU; at a 512-token batch the switch should do exactly that for the expert matmuls, since each expert then gets 16 tokens, under the default threshold of 32.

## 2. Conditions

- Model: freakyskittle's `Cyber-Frost-35B-GGUF`, its `Q6_K` files, a fine-tune of Qwen4-35B-A3B: 41 layers, 256 experts, 8 used per token.
- Every layer on the GPU but the experts of all 40 repeating layers, on the CPU by `-ncmoe 40`, the model mapped from disk (`-lm mmap`).
- Hardware: an RTX 4050 Laptop GPU with 6 GB, a 6-core Zen 4 laptop CPU with AVX-512, 32 GB of RAM; the server in a memory cgroup of 24.6 GiB, so the experts, about 26 GiB, don't all fit in memory at once.
- Accuracy: `llama-perplexity` on wikitext-2-raw's `wiki.test.raw`, 3 chunks of 4,096 tokens, `-ub 512`, a `q8_0` KV cache on the GPU, flash attention on, 3 threads.
- Speed: `llama-server`, 6 threads and 12 for batches, 131,072 tokens reserved, a `q8_0` KV cache on the GPU; per server, a first read of 4,096 new tokens right after loading, then three more reads of new 4,096-token text, the last writing 224 tokens greedily. One server per row.

The base logits, from plain llama.cpp:

```sh
llama-perplexity -m Cyber-Frost-35B-Q6_K-00001-of-00002.gguf -f wiki.test.raw -c 4096 --chunks 3 -b 2048 -ub 512 -ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -t 3 -tb 3 --override-kv tokenizer.ggml.pre=str:qwen4 -lm mmap -fit off --kl-divergence-base base.bin
```

The comparisons: the same command with `--kl-divergence`, from this fork under `GGML_OP_OFFLOAD_MOE_AWARE=1`, and from plain llama.cpp with `--no-op-offload`.
The tokenizer override: this file names its pre-tokenizer `qwen35`, while its tokens and merges are Qwen4's byte for byte, and only `qwen4` sets `ignore_merges`.

## 3. Results

Accuracy, against the base (perplexity 5.6304 +/- 0.1780):

| | Mean KL | Same top token |
|---|---|---|
| This fork, the switch on | 0.01728 +/- 0.00066 | 95.05 +/- 0.28 % |
| Plain llama.cpp, `--no-op-offload` | 0.01728 +/- 0.00066 | 95.05 +/- 0.28 % |

Speed, tokens per second:

| | First read | Next three reads | Writing |
|---|---|---|---|
| Plain llama.cpp, default offload | 18.8 | 155.1, 189.4, 200.0 | 27.5 |
| This fork, `--no-op-offload` | 83.3; 88.2 | 205.6, 247.9, 224.4; 198.7, 260.0, 263.8 | 26.9; 19.5 |
| This fork, the switch on, `-ub 512` | 109.6 | 200.3, 254.7, 255.1 | 27.9 |
| This fork, the switch on, `-ub 2048` | 43.5 | 202.6, 236.2, 407.7 | 28.0 |

## 4. Verdict

- The switch changes no number: with it on, the logits equal plain llama.cpp's with `--no-op-offload` to every digit shown, as they should at a 512-token batch. The drift of both from the base, 0.0173, is the CPU's matmul kernels against the GPU's, an ordinary change of placement.
- At a 512-token batch it reads like `--no-op-offload`, the expert weights staying on the CPU, about 5 times faster than the default's first read after loading and a little faster after.
- At a 2,048-token batch each expert gets 64 tokens, so the weights go to the GPU again: the first read after loading is slow, as with the default, while a warm read reached 407.7 tokens per second; that figure is one read of one run and is not yet a claim.
- Unlike `--no-op-offload`, the switch leaves every other host-held matmul to llama.cpp's own threshold, and it adjusts with the batch size, so it serves setups whose batch size varies.

## 5. Not covered

- Repeats: every speed row is one server; the 407.7 at `-ub 2048` is to be repeated.
- The CPU ran within a few degrees of its thermal limit during these rows: the speed of rows of the same kind compares, a small gap between them does not.
- Other models and other GPUs; models without experts, which the switch leaves as they are.
