# Three-bit Qwen3.8-27B on the RTX 5090

The encoder reads the original BF16 safetensors from Qwen checkpoint revision `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c`. It quantizes each row of the 498 two-dimensional text tensors, including the vocabulary embedding and output head. It copies the other 353 text tensors as BF16. The optional native MTP draft uses its own losslessly packed weights.

Each CUDA warp handles 128 consecutive weights. It saves the largest absolute value exactly in BF16 and uses the earliest index to break ties. It estimates the RMS of the remaining 127 values, then alternates nearest-level assignment and least-squares scale fitting four times. After rounding the scale to FP16, it assigns each ordinary weight a sign and one of four magnitudes, 0.2451, 0.756, 1.3439 or 2.152 times that scale. Each group uses 48 bytes of bitplanes, two bytes of scale and four bytes for the outlier and its position. This gives 3.375 bits per matrix weight including metadata. The persistent CUDA kernel reconstructs those weights inside the FP32 projections. [Encoder](encode.cu) · [GPU projections](project.cuh)

The text pack occupies 10.57 GiB including the small tensors and layout. The packer sampled 1,019,904 values across all matrices and verified the BF16 outlier bits. The relative RMS reconstruction error over those sampled weights was 16.93%. The packer samples groups from each matrix's first chunk. The quality evaluation below measures the resulting change in model predictions. [Pack receipt](../receipts/q3-pack.json) · [Pack file hashes](../receipts/q3-pack.sha256)

## Reproduce

Set `Q` to a data directory and `SRC` to the unpacked checkpoint. The timing runner reads `baseline.jsonl`, `additional.jsonl` and `qwen-followers/` from `Q`, as in the BF16 run. Select the intended physical GPU with `CUDA_VISIBLE_DEVICES` before running the commands. Build for the RTX 5090 from the repository root.

```sh
L=cuda/qwen3.8-27b
nvcc -O3 -arch=sm_120 -shared -Xcompiler=-fPIC "$L/q3/encode.cu" -o "$Q/encode.so"
python "$L/q3/pack.py" "$SRC" "$Q/q3-pack" "$Q/encode.so"
python "$L/pack_mtp.py" "$SRC" "$Q/mtp-pack"
nvcc -O3 -arch=sm_120 -DQWEN_THREE_BIT -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-q3.so"
nvcc -O3 -arch=sm_120 -DQWEN_THREE_BIT -DQWEN_NATIVE_MTP -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-q3-mtp.so"
python "$L/runner.py" "$Q" "$Q/q3-history.jsonl" --three-bit
python "$L/runner.py" "$Q" "$Q/q3-mtp.jsonl" --three-bit --mtp
```

For the quality comparison, `BF16_RUN` contains the previously verified 56 BF16 generations, and `WIKI_TEST` is the WikiText-103 raw test parquet from Salesforce revision `b08601e04326c79dfdd32d625aee71d232d685c3` (SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`). Select its first 16 passages with at least 64 Qwen tokens and use at most 257 tokens per passage, starting with the first token as context. Replay both sets of prefixes in eager Transformers FP32. The independent Torch decoder reconstructs each Q3 matrix from its bitplanes. The additional replay scores the Q3 kernel's own generated trajectories. The saved reference logits require approximately 9 GiB of temporary storage.

```sh
python "$L/q3/quality_inputs.py" "$BF16_RUN" "$WIKI_TEST" "$SRC/tokenizer.json" "$Q/quality-inputs.jsonl"
cat "$Q/quality-inputs.jsonl" "$Q/q3-history.jsonl" > "$Q/quality-and-own.jsonl"
python "$L/verify.py" "$SRC" "$Q/quality-inputs.jsonl" "$Q/bf16-quality.jsonl" --save-logits "$Q/reference-logits"
python "$L/verify.py" "$SRC" "$Q/quality-and-own.jsonl" "$Q/q3-quality.jsonl" --q3-pack "$Q/q3-pack" --compare-logits "$Q/reference-logits"
```

## Single-card generation

On local RTX 5090 GPU 0, both Q3 kernels generated 120 tokens for each of the same 56 short prompts, one request at a time. Each mode ran one warm round. Pooled throughput divides 56 × 119 output intervals by the sum of the full-request times minus the sum of the matched one-token request times. The target and its FP32 arithmetic were identical across the two modes.

| Guess source | Pooled decode tok/s | Slowest | Fastest | Requests over 40 tok/s |
|---|---:|---:|---:|---:|
| History and follower table | 37.06 | 30.23 | 64.30 | 12/56 |
| Native two-token MTP | 60.26 | 47.21 | 72.72 | 56/56 |

Native MTP improved pooled throughput by 62.6%. Both runs returned identical sequences across all 56 prompts. Comparing free-running greedy outputs to the original BF16 checkpoint, 49/56 first tokens and 1/56 full completions matched. The median common prefix was six generated tokens. The BF16 throughput benchmark used a different GPU. [History timings and IDs](../receipts/q3-history.jsonl.gz) · [Native MTP timings and IDs](../receipts/q3-mtp.jsonl.gz) · [Original BF16 IDs](../receipts/persistent.jsonl.gz)

## Model quality

Independent eager FP32 replay using the reconstructed Q3 weights agreed with every Q3 kernel decision on its own 56 generated trajectories, **6,720/6,720**. Eager replay of the BF16 checkpoint also reproduced all 6,720 original BF16 decisions on this RTX 5090. The quantization changed which token ranked first on 821 of those 6,720 BF16 prefixes.

| Shared prefixes | Next-token top-1 agreement, BF16 and Q3 | Mean KL(BF16 ‖ Q3), nats/token | Increase in target-token NLL, nats/token |
|---|---:|---:|---:|
| BF16 greedy continuations | 5,899/6,720 (87.78%) | 0.1250 | 0.1131 |
| WikiText-103 raw test sample | 2,067/2,609 (79.23%) | 0.1781 | 0.1595 |

On the 16 sampled WikiText passages, observed next-token perplexity increased from **10.34 with BF16 to 12.13 with Q3**, a 17.3% increase. This estimate covers 2,609 natural-text next-token targets. Greedy agreement uses the same prefix for both models at each position. [Input IDs](../receipts/quality-inputs.jsonl.gz) · [BF16 reference](../receipts/bf16-quality.jsonl.gz) · [Q3 reference and probability comparisons](../receipts/q3-quality.jsonl.gz)

## Same-card vLLM comparison and Lightning profile

On GPU 0 of the same RTX 5090 host, vLLM 0.34.0 delivered **147.79 decode tok/s** using the RadixArk mixed NVFP4/FP8 target with native two-token MTP. Lightning Q3 delivered **60.26**, giving vLLM 2.45 times the throughput on these different weight formats and execution paths. Both measured the same 56 prompt IDs, batch size one, 120 greedy output tokens and a warm engine. The vLLM run used FlashInfer B12x NVFP4 linear kernels, Triton attention, BF16 KV and CUDA graphs. Full-turn rates including prefill were 124.34 and 52.12 tok/s, respectively. [vLLM receipts](../receipts/5090-vllm-mixed-mtp.jsonl.gz) · [Checkpoint hashes](../receipts/5090-vllm-mixed-checkpoint.json)

On Q3 prompt indices 0, 17, 35 and 55, the persistent kernel committed 476 additional tokens in 183 additional target passes. The GPU timer measured 39.64 ms per additional pass. Target attention input projections took 24.4% of decode time, attention output projections 5.9%, MLP gate/up 36.4%, MLP down 16.1%, the vocabulary head 3.4%, the assistant 10.7%, attention state and attention computation 2.2%, and remaining work 0.9%. Each interval includes its synchronization and adjacent preparation. This is a phase timing of Lightning. The two-engine comparison alone cannot separate arithmetic, memory access and differences in the precision or scheduling. [GPU timing samples](../receipts/q3-mtp-profile.json)

```sh
L=cuda/qwen3.8-27b
python "$L/compare_mtp.py" "$Q" "$Q/vllm-mixed-mtp.jsonl" --mixed-nvfp4 "$MIXED_MODEL"
python "$L/q3/profile/instrument.py" "$L" "$Q/profile.cu"
nvcc -O3 -arch=sm_120 -shared -Xcompiler=-fPIC -DQWEN_THREE_BIT -DQWEN_NATIVE_MTP -I"$L" "$Q/profile.cu" -o "$Q/profile.so"
python "$L/q3/profile/run.py" "$Q" "$Q/profile.so"
```
