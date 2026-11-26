# Gemma 4 E2B on one RTX 5090

## Concurrent attention across the three slots

On a second RTX 5090 (PCI C1:00.0), Lightning reached **354.20 estimated decode tok/s** and **325.34 full-turn tok/s**. Mean first-token time was **32.87 ms**. The 54 wall-clock measurements cover the original 18 prompts with 120 outputs and three repetitions. [Standalone runs](receipts/attention-standalone.jsonl.gz)

All 2,160 output IDs matched both the November 25 Metal outputs and guessing-off CUDA. The follower policy accepted 960 extra positions, including known prompt positions, across 1,597 passes. Six additional prompts matched the previous CUDA kernel and guessing-off execution, as did a 508-token input continued across the sliding window. A seven-block test exercised multiple attention jobs per block. [Original suite checks](receipts/attention-correctness.jsonl.gz) · [Additional checks and input IDs](receipts/attention-extra-checks.jsonl.gz)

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
