# GPU work log

## 2026-11-26 · CUDA checkpoint

- Started from Lithos bundle commit cf749b29 and Sayer's November 25 Gemma 4 E2B trial. The first CUDA turn reproduced 12 known IDs. The first three-slot implementation reached 190.15 decode tok/s on one RTX 5090.
- Rebuilt the 12-bit tables from pinned BF16 shards and the follower tables from 87,684,139 corpus entries. A second build compared byte-for-byte. For the November measurements the repository-prose input was the original Lithos checkout.
- Kept weights resident across prompt, layer and token loops. Aligned vector loads and direct reads from the producer's exchange buffers brought the 512-thread variant to 260.04 decode tok/s. Using 128 blocks of 1,024 threads raised that to 291.15.
- Reproduced all 2,160 Metal output IDs with guessing on and off. Paired with stock vLLM on the same 5090, the result was 292.31 versus 253.91 decode tok/s. llama.cpp measured 228.34 tok/s independently. [Results and raw receipts](cuda/gemma4-e2b/RESULTS.md)
- Saved the port in the Lithos checkout as commit 3e078788. This standalone checkout carries the CUDA source, the reference score and Lion, the Metal implementation, the saved prompts and the benchmark receipts. Model and corpus downloads live outside Git.

## 2026-11-26 · 350 tok/s target

- Pushed the first standalone checkpoint, `0112a53`, to the private SSH origin `git@github.com:quivent/lightning.git` and verified the remote commit.
- Timed the stages of a full persistent pass. Splitting the eight heads across all three positions and specializing the two head widths brought the 18-prompt result to 343.71 decode tok/s on the RTX 5090 at PCI C1:00.0.
- Prepared each query, key and value in the attention block that consumes it. Reused the rotary coefficients for the whole pass and removed one grid-wide wait per layer. With the same model and follower tables this reached 354.20 decode and 325.34 full-turn tok/s. The original 18 prompts matched Metal and guessing-off CUDA on every output ID.
- Also tried raw BF16 projections, wider grids, striped packed loads and shared-memory attention partials. The selected schedule preserves the original packed weights and FP32 residual normalization.
- Froze six additional prompts after selecting the kernel. Checked the new path against the previous checkpoint and guessing-off execution on those prompts and across the 512-position sliding window. [Measurements and receipts](cuda/gemma4-e2b/RESULTS.md)

- Alternating with stock vLLM on C1:00.0 produced 358.16 versus 253.25 decode tok/s. On six held-out prompts the rates were 377.20 and 253.59. All 54 standalone llama.cpp outputs on the original suite matched Lightning. Alternating the two CUDA checkpoints on E1:00.0 measured 356.71 versus 289.32 tok/s on identical trajectories.
