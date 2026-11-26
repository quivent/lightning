# GPU work log

## 2026-11-26 · CUDA checkpoint

- Started from Lithos bundle commit cf749b29 and Sayer's November 25 Gemma 4 E2B trial. The first CUDA turn reproduced 12 known IDs. The first three-slot implementation reached 190.15 decode tok/s on one RTX 5090.
- Rebuilt the 12-bit tables from pinned BF16 shards and the follower tables from 87,684,139 corpus entries. A second build compared byte-for-byte. For the November measurements the repository-prose input was the original Lithos checkout.
- Kept weights resident across prompt, layer and token loops. Aligned vector loads and direct reads from the producer's exchange buffers brought the 512-thread variant to 260.04 decode tok/s. Using 128 blocks of 1,024 threads raised that to 291.15.
- Reproduced all 2,160 Metal output IDs with guessing on and off. Paired with stock vLLM on the same 5090, the result was 292.31 versus 253.91 decode tok/s. llama.cpp measured 228.34 tok/s independently. [Results and raw receipts](cuda/gemma4-e2b/RESULTS.md)
- Saved the port in the Lithos checkout as commit 3e078788. This standalone checkout carries the CUDA source, the reference score and Lion, the Metal implementation, the saved prompts and the benchmark receipts. Model and corpus downloads live outside Git.
