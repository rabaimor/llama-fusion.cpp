# llama-fusion.cpp

**An engine built for the model, instead of the other way around.**

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that fuses techniques not yet in mainline into one engine: looped models, machines pooled over the network, pipelined speculation, and attention on the CPU for long contexts.
It is built around specific models and setups, to get the most out of each one.
A piece general enough for every llama.cpp user is offered upstream as a pull request once it passes its checks; a trick that pays off only for one model or one kind of setup stays here.
It is developed in the open, and contributions are welcome: [AGENTS.md](../AGENTS.md) says how, for you and for the coding agent you bring.

This README is the fork's own, kept in `.github/` so that GitHub shows it while llama.cpp's own [README](../README.md) stays as it is upstream.
Building, running and everything else that README covers work the same here.

## 1. Status, 2026-12-08

- `main` is llama.cpp [b12980](https://github.com/ggml-org/llama.cpp/releases/tag/b12980), commit `a4e5552`, with this README, the fork's issue form and its guide for contributors, and the first piece, the first part of section 2: attention on the CPU for Qwen4, its accuracy checked against plain llama.cpp, [the record](../fusion/checks/2026-12-05-cpu-attention-qwen4.md).
- On `main` since 2026-12-08: MoE-aware op offload, `GGML_OP_OFFLOAD_MOE_AWARE=1`, the first part of section 2's "Where the experts run", checked for accuracy and speed, [the record](../fusion/checks/2026-12-08-moe-aware-offload.md).
- `wip/qwen4-loop`, on top of `main`, holds a port of a trained loop for Qwen4: clean under the compiler's syntax check, not yet built or run.

## 2. The road

### Attention where the cache lies

- With the KV cache in host memory, `-nkvo`, and flash attention on, plain llama.cpp runs each new token's attention on the GPU, so every layer's K and V, the whole context's worth, are copied over PCIe for that one token.
- In Qwen4's sparse attention a new token reads only the blocks of the cache its indexer keeps, about the same number of cells at any depth, so this runs a one-token batch's attention and the indexer's reads on the CPU, where the cache already is; a prompt's batch still runs on the GPU, where one copy serves all of its tokens.
- Over a dense cache the copy wins, attention on the CPU being slower, so the change is limited to Qwen4's sparse attention, and every other model keeps llama.cpp's own path.
- On `main` since 2026-12-05: on Qwen4 it drifts from plain llama.cpp no more than moving the cache to the GPU does, by [its record](../fusion/checks/2026-12-05-cpu-attention-qwen4.md); its speed is still to be measured.

### Where the experts run

- With a MoE model's experts held in host memory (`-ncmoe`, `-ot`), llama.cpp copies an expert matmul's weights to the GPU whenever its batch reaches 32 tokens, though each expert sees only a fraction of them: in a 512-token batch of a model routing 8 of 256 experts, about 16 tokens each.
- `GGML_OP_OFFLOAD_MOE_AWARE=1` counts that fraction instead, so the weights stay on the CPU until each expert serves enough tokens to repay the copy; off by default, since whether the copy or the CPU wins depends on the CPU threads available.
- On `main` since 2026-12-08, after ik_llama.cpp's offload rule; exact against llama.cpp's own `--no-op-offload` at a 512-token batch, by [its record](../fusion/checks/2026-12-08-moe-aware-offload.md).

### Looped models

- Running a block of a model's middle layers more than once per token, as the loop adapters trained for Qwen4 do; the first port is on `wip/qwen4-loop`.
- A mode where every pass shares one KV cache, so the cache stays the size of one pass's at any number of passes.
- In a pool of machines, a fast machine that would wait on a slower one loops for quality instead.

### Pooling machines

- One model across the memory of several machines on a local network or a direct cable, phones among them later, building on llama.cpp's RPC backend.

### Pipelined speculation

- Keeping every machine of a pool busy, after [PipeInfer](https://arxiv.org/abs/2407.11798)'s asynchronous pipelined speculation.

## 3. Setups

Measured recipes, each naming a model, the machines, the flags, the speed and the conditions it was measured under, added as pieces pass their checks; [AGENTS.md](../AGENTS.md) says how to add one.
None yet: no number goes here without its record.

## 4. Branches

- `main` holds only checked work and is never force-pushed.
- `wip/*` branches hold work in progress and may be rebased.
- `keep/*` branches hold what llama.cpp dropped, a model, a format or a kind of hardware, on the last upstream commit that supported it, for as long as someone tends them; none yet.
- `master` is llama.cpp's own branch, never committed to here, the base for pull requests upstream.

## 5. Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml), by Georgi Gerganov and the ggml authors: everything here is built on them.
- Shokou1's [loop patch for llama.cpp](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-2x-q4), MIT: the loop's schedule of passes extends it.
- Jason Titus's [loop math](https://github.com/jasontitus/loopedqwen-next), MIT: the loop's entry and mixers follow it.
- sliderforthewin's [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT: the trained adapter the loop's converter reads, which stays on Hugging Face.
- [PipeInfer](https://arxiv.org/abs/2407.11798), by Branden Butler, Sixing Yu, Arya Mazaheri and Ali Jannesari.
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), by Iwan Kawrakow and its contributors, MIT: the MoE-aware offload follows its offload rule for expert matmuls; its notice is in [licenses/](../licenses/LICENSE-ik_llama.cpp).
- A piece that builds on someone else's work credits it in its own commit and here, with its license, when it lands.

## 6. License

MIT, as llama.cpp's own: [LICENSE](../LICENSE).
Code taken from others keeps its own notice, in `licenses/` on the branch that carries it.
