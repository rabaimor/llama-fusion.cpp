# llama-fusion.cpp

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that fuses techniques not yet in mainline into one engine: looped models, machines pooled over the network, pipelined speculation, and attention on the CPU for long contexts.
It is built around specific models and setups, to get the most out of each one.
A piece general enough for every llama.cpp user is offered upstream as a pull request once it passes its checks; a trick that pays off only for one model or one kind of setup stays here.
It is developed in the open, and contributions are welcome.

This README is the fork's own, kept in `.github/` so that GitHub shows it while llama.cpp's own [README](../README.md) stays as it is upstream.
Building, running and everything else that README covers work the same here.

## 1. Status, 2026-12-05

- `main` is llama.cpp [b12980](https://github.com/ggml-org/llama.cpp/releases/tag/b12980), commit `a4e5552`, with nothing changed but this README.
- `wip/cpu-attention` holds the first piece, the first part of section 2; its accuracy check against plain llama.cpp is running.
- A port of a trained loop for Qwen4 is written and clean under the compiler's syntax check, but not yet built or run; it gets a branch of its own once its credits are in place.

## 2. The road

### Attention where the cache lies

- With the KV cache in host memory, `-nkvo`, and flash attention on, plain llama.cpp still runs each new token's attention on the GPU, so every layer's K and V, the whole context's worth, are copied over PCIe for that one token.
- This runs a one-token batch's attention on the CPU, where the cache already is; a prompt's batch still runs on the GPU, where one copy serves all of its tokens.
- Plain llama.cpp already keeps attention on the CPU this way when flash attention is off.
- For Qwen4's sparse attention, the indexer that picks which blocks of the cache a token reads stays on the CPU too, and the CPU's flash attention skips the blocks left out, so a new token's attention reads about the same number of cells at any depth.

### Looped models

- Running a block of a model's middle layers more than once per token, as the loop adapters trained for Qwen4 do.
- A mode where every pass shares one KV cache, so the cache stays the size of one pass's at any number of passes.
- In a pool of machines, a fast machine that would wait on a slower one loops for quality instead.

### Pooling machines

- One model across the memory of several machines on a local network or a direct cable, phones among them later, building on llama.cpp's RPC backend.

### Pipelined speculation

- Keeping every machine of a pool busy, after [PipeInfer](https://arxiv.org/abs/2407.11798)'s asynchronous pipelined speculation.

## 3. Setups

Measured recipes, each naming a model, the machines, the flags, the speed and the conditions it was measured under, added as pieces pass their checks.
None yet: no number goes here without its record.

## 4. Branches

- `main` holds only checked work and is never force-pushed.
- `wip/*` branches hold work in progress and may be rebased.
- `master` is llama.cpp's own branch, never committed to here, the base for pull requests upstream.

## 5. Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml), by Georgi Gerganov and the ggml authors: everything here is built on them.
- [PipeInfer](https://arxiv.org/abs/2407.11798), by Branden Butler, Sixing Yu, Arya Mazaheri and Ali Jannesari.
- A piece that builds on someone else's work credits it in its own commit and here, with its license, when it lands.

## 6. License

MIT, as llama.cpp's own: [LICENSE](../LICENSE).
