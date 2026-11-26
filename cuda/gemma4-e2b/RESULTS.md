# Gemma 4 E2B on one RTX 5090

## Final streaming-weight schedule

Gemma 4 E2B BF16 weights, greedy decoding, one request at a time, 120 generated tokens. Lightning and stock vLLM 0.34.0 stayed resident on the same RTX 5090 at PCI C1:00.0. Five repetitions alternated the order of the engines across prompts and rounds. The final build streams packed weights, reads each three-position input once for paired projections, and publishes stage completion with a device-scope counter. The original three-slot guessing policy was used throughout. [All 360 paired requests, timings and token IDs](receipts/stream-paired.jsonl.gz)

| Short-prompt set | Lightning decode tok/s | vLLM decode tok/s | Decode gain | Lightning full-turn tok/s | vLLM full-turn tok/s |
|---|---:|---:|---:|---:|---:|
| Original 18 | 411.64 | 253.34 | 62.5% | 377.81 | 241.45 |
| Six held out | 433.70 | 252.63 | 71.7% | 384.86 | 241.14 |
| Eight confirmation prompts | 385.71 | 252.29 | 52.9% | 341.00 | 240.08 |
| All 14 additional short prompts | 404.91 | 252.44 | 60.4% | 358.51 | 240.53 |

On the original suite, Lightning won all 18 per-prompt decode comparisons and exceeded a 50% gain on 13. The pooled gain by round ranged from 61.8% to 63.2%. A 10,000-resample prompt-block bootstrap gave a 95% interval of 54.7–70.7% for this suite. Resampling the 14 additional short prompts gave 46.6–74.6%. These intervals describe sensitivity to the prompts in each fixed set. Mean time through the first token on the original set was 28.54 ms for Lightning and 27.28 ms for vLLM. The six held-out cases were set aside before the streaming-weight work. The eight confirmation cases were written after selecting the final kernel. [Prompts for the six](receipts/holdout.json) · [Prompts for the eight](receipts/confirmation.json) · [Paired summary calculation](summarize.py)

An isolated five-round run of the final build gave 402.27 decode and 369.76 full-turn tok/s. On the same card the earlier isolated llama.cpp BF16 comparison measured 229.21 and 225.13. The 417.37 standalone development measurement used a different implementation. [Final standalone requests](receipts/stream-standalone.jsonl.gz) · [Standalone llama.cpp](receipts/attention-llama.jsonl.gz)

A separate run of vLLM’s two-token GPU n-gram proposer on C1:00.0 measured 230.44 decode and 221.75 full-turn tok/s over 54 original-suite requests. Its mean first-token time was 24.73 ms. [GPU n-gram requests](receipts/stream-ngram.jsonl.gz)

### Independent numerical checks

- The official Google checkpoint under Hugging Face Transformers 5.22.2, using eager attention, FP32 weights and highest-precision FP32 matrix multiplication, selected the same token on **4,320 of 4,320 positions**. Each of 36 recorded Lightning trajectories was teacher-forced through the separate implementation. All 120 decisions per turn were checked. [Per-position FP32 argmaxes](receipts/stream-fp32.jsonl.gz) · [Verifier](verify_fp32.py)
- All 2,160 original generated IDs agreed with the prior Metal kernel. Guessing on and off agreed on all 36 complete trajectories. Independent llama.cpp BF16 output matched all 18 original prompts and 33 of the 36 overall. In a separate stock vLLM BF16 log-probability audit, 17 of 36 trajectories matched. At the first differing position on the other 19, the CUDA choice was always in vLLM’s top two, at most 0.125 log-probability units below its chosen token. [Metal and guessing checks](receipts/stream-correctness.jsonl.gz) · [llama.cpp outputs](receipts/stream-llama-verify.jsonl.gz) · [First-divergence scores](receipts/stream-logit-audit.jsonl.gz)
- Fourteen additional cases covered grids of 1–128 blocks, multiple attention jobs on one block, vocabulary limits, the sliding-window transition and all 2,048 usable positions. They matched guessing-off CUDA and the first CUDA checkpoint, with pass and acceptance counts accounting for every position. NVIDIA Compute Sanitizer reported zero errors in focused memcheck and synccheck runs and zero shared-memory hazards in racecheck on a one-pass turn. [Boundary results](receipts/stream-validation.jsonl.gz) · [Sanitizer results](receipts/stream-sanitizer.json)
- An instrumented build timed the interval from the first output-producing pass to the last, counting only tokens produced after the first pass. The original suite gave **397.11 tok/s directly versus 397.19** by subtracting a separate one-token GPU event time, both on PCI A1:00.0. Host wall time determines the headline results above. [Device timestamps](receipts/stream-timestamp.jsonl.gz)

### Context-length sweep

These four synthetic inputs repeat a passage to reach the selected lengths. Their decode rates depend on the resulting continuations. Lightning processes known prompt positions through the same three-slot kernel. Its first-token time grew with input length, and vLLM had higher full-turn throughput on all four cases. The full runs returned 120 IDs from each engine. [Input IDs](receipts/context-sweep.json.gz) · [Same-launch timing cross-checks](receipts/stream-long-timing.jsonl.gz)

| Input tokens | Lightning first token, ms | vLLM first token, ms | Lightning decode tok/s | vLLM decode tok/s | Lightning full-turn tok/s | vLLM full-turn tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 154.32 | 29.68 | 322.09 | 254.20 | 229.10 | 241.06 |
| 512 | 663.43 | 29.25 | 442.63 | 252.73 | 128.72 | 239.95 |
| 1,024 | 1,414.96 | 33.08 | 650.48 | 249.23 | 75.10 | 235.04 |
| 1,928 | 2,858.53 | 56.88 | 582.98 | 249.30 | 39.18 | 224.63 |

## Concurrent attention across the three slots

On a second RTX 5090 (PCI C1:00.0), Lightning reached **354.20 estimated decode tok/s** and **325.34 full-turn tok/s**. Mean first-token time was **32.87 ms**. The 54 wall-clock measurements cover the original 18 prompts with 120 outputs and three repetitions. [Standalone runs](receipts/attention-standalone.jsonl.gz)

All 2,160 output IDs matched both the November 25 Metal outputs and guessing-off CUDA. The follower policy accepted 960 extra positions, including known prompt positions, across 1,597 passes. Six additional prompts matched the previous CUDA kernel and guessing-off execution, as did a 508-token input continued across the sliding window. A seven-block test exercised multiple attention jobs per block. [Original suite checks](receipts/attention-correctness.jsonl.gz) · [Additional checks and input IDs](receipts/attention-extra-checks.jsonl.gz)

Alternating Lightning and stock vLLM on C1:00.0 gave the following pooled rates. Both models stayed resident, and the first engine alternated across prompts and rounds. [Paired requests and IDs](receipts/attention-vllm.jsonl.gz)

| Engine | Estimated decode tok/s | Full-turn tok/s | Mean first token, ms |
|---|---:|---:|---:|
| Lightning | 358.16 | 328.79 | 32.71 |
| Stock vLLM BF16 | 253.25 | 241.83 | 26.33 |

Lightning led all 18 per-prompt averages on both throughput measures. Its pooled gains were 41.4% for decode and 36.0% for full turns. Each engine followed its own greedy trajectory. Six of the 18 complete outputs matched between engines.

A separate alternating comparison on the RTX 5090 at PCI E1:00.0 measured **356.71 versus 289.32** decode tok/s for the new schedule and the first CUDA checkpoint respectively. Both kernels used the same resident weights and produced identical tokens. This isolates the schedule change on a single card. [Paired CUDA checkpoints](receipts/attention-checkpoint.jsonl.gz)

On six prompts frozen after kernel selection, Lightning measured **377.20** decode and **334.75** full-turn tok/s, against **253.59** and **242.34** for paired stock vLLM. Mean times to first token were 42.99 and 25.92 ms respectively. All six prompt averages favored Lightning for both throughput measures. Three complete greedy outputs matched vLLM. [Held-out prompts](receipts/holdout.json) · [Paired measurements](receipts/attention-holdout.jsonl.gz)

On C1:00.0, standalone llama.cpp measured **229.21** decode and **225.13** full-turn tok/s on the original suite. It averaged 13.83 ms through the first token. The 120 output IDs agreed with Lightning on all 54 requests. [llama.cpp measurements](receipts/attention-llama.jsonl.gz)

## First CUDA checkpoint

[target evidence] Linux, one RTX 5090 at PCI 81:00.0, CUDA 13.2. Gemma 4 E2B text, one request at a time, 18 saved prompts, 7–48 input tokens, exactly 120 generated tokens, three repetitions. These prompts also served in development. No trained draft model was used. Build commands, model revisions and timing definitions are in the [rebuild instructions](README.md).

| Standalone engine | Estimated decode tok/s | Full-turn tok/s | Mean time through first token, ms |
|---|---:|---:|---:|
| Lithos, one launch, three slots | 291.15 | 268.30 | 38.54 |
| vLLM 0.34.0, BF16 greedy | 248.82 | 238.69 | 24.50 |
| llama.cpp aee03fbe, BF16 greedy | 228.34 | 224.52 | 13.33 |
| vLLM 0.34.0, two-token GPU n-gram | 224.23 | 215.66 | 25.71 |

Independent engine runs on the same card gave a 17.0% decode gain and a 12.4% full-turn gain over stock vLLM. The original CUDA port measured 190.15 decode tok/s. Vector input loads, reading completed rows directly from the exchange, limiting head work to its consumer blocks and selecting the launch geometry brought it to the row above. [All standalone requests and token IDs](receipts/standalone.jsonl.gz)

With both engines loaded on the same card and the first engine reversed across prompts and rounds, Lithos measured **292.31** decode and **269.26** full-turn tok/s. Stock vLLM measured **253.91** and **242.40**. The paired gains were **15.1%** and **11.1%**. Across the 18 per-prompt averages, Lithos won 16 decode and 18 full-turn comparisons. The paired first-token times averaged 38.56 and 26.37 ms respectively. [All alternating measurements](receipts/paired.jsonl.gz)

Every CUDA turn reproduced the prior Metal kernel's 120 generated IDs and the same CUDA kernel with guessing disabled. Across one run of each prompt, the 2,557 prompt and decode positions took 1,597 passes, with 960 extra positions accepted. This count includes known prompt positions. All 18 trajectories also matched llama.cpp. Complete 120-token agreement with isolated stock vLLM was 11/18, with GPU n-gram vLLM 7/18, with paired stock vLLM 6/18, and with the saved MLX runs 8/18. The comparison measures each engine's greedy generation after any divergence. [Geometry checks](receipts/correctness.jsonl.gz)

A separate 508-token input continued for 32 tokens across the 512-position sliding window. Guessing on and off produced identical IDs. The 539 positions took 191 passes with guessing and 539 without it. This checks agreement between the two CUDA execution modes for this input. [Window run](receipts/window.json)

Independent review checked the raw timings, prompt count, token comparisons and synchronization in the CUDA source. Performance on unseen prompts, long turns and concurrent requests remains unmeasured.
