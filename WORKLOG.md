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

## 2026-11-26 · Pursuing a 50% paired decode gain

- Kept the model, three candidate slots, follower tables and verification policy fixed. Tested two and four slots, split projection rows, fused input loads, streaming cache hints and device-scope barriers. Also tried native BF16 tensor-core projections with high/low activation parts. The final build streams the packed weights, reuses three FP32 inputs across K/V and gate/up, and publishes each grid phase with an acquire/release arrival counter. It retains the previous FP32 normalization order.
- A development variant reached 417.37 standalone decode tok/s on the original suite in three rounds. The unified implementation reached 402.27 decode and 369.76 full-turn tok/s in five rounds. The first-token mean was 28.71 ms. The model and tables stay outside Git.
- Verified every saved Metal ID with guessing on and off. Fourteen separate cases checked the older CUDA checkpoint, acceptance accounting, grids of 1–128 blocks and contexts up to the full 2,048 positions. Compute Sanitizer memcheck reported zero errors on a one-pass three-position turn containing the maximum vocabulary ID.
- Added an optional build that timestamps first and last output commits on-device. On PCI A1:00.0 the direct post-first-pass rate was 397.11 tok/s and the two-request GPU-event estimate was 397.19 on the same 18 prompts.
- The initial cross-engine stress run found that vLLM and llama.cpp allowed 119 outputs at 1,929 input tokens. Repeated the full comparative sweep with 1,928 inputs, which leaves room for 120 outputs under every engine's 2,048-token limit.

- Completed five alternating rounds on 36 prompts. On the original suite Lightning reached 411.64 decode tok/s versus 253.34 for stock vLLM and 377.81 full-turn tok/s versus 241.45. Fourteen additional short prompts gave a 60.4% pooled decode gain. The four context-length cases exposed the cost of serial prompt processing. [Final comparison](cuda/gemma4-e2b/RESULTS.md)
- Independently teacher-forced every generated prefix through the official checkpoint in eager FP32. All 4,320 argmax decisions matched. Checked first disagreements with vLLM's top-five scores and ran memcheck, synccheck and racecheck. The current cubin is installed at the usual data path. The optional timing build stays separate.
- Rebuilt the final cubin from committed source and compared it byte for byte with the timed binary. Rechecked all 360 paired rows and 36 FP32 trajectories against the stored IDs. On the same card, an additional 54-request run of two-token GPU n-gram vLLM measured 230.44 decode tok/s.

## 2026-11-26 · Dense Gemma 4 31B bring-up

- Bound all 832 BF16 text tensors from Google's pinned 31B checkpoint. The packer independently decoded each of the 30,696,013,824 matrix values and checked it against the source. It copied the other 1,331,516 values directly.
- Adapted the score's three-slot CUDA schedule to 60 layers, grouped-query attention, and the global layers' shared K/V projection. Reused the E2B follower tables and policy. The initial 128-block build produced token 100 on the 30-token reference prompt, matching the independent CPU FP32 result.
- Recompiled the shared source for E2B on the RTX 5090 and checked all 18 original 120-token trajectories against the saved Metal runs with guessing enabled and disabled. [31B build and verification instructions](cuda/gemma4-31b/README.md)

## 2026-11-26 · 31B same-card comparison

- Swept seven grid sizes on an RTX PRO 6000 Blackwell Max-Q and selected 168 blocks. Tested a second weight layout with coalesced warp reads and distributed speculative KV commits. The original layout completed the three-prompt follow-up faster and supplied all reported timings.
- Measured 34.51 decode tokens/s versus 19.00 for stock vLLM over 18 prompts and three rounds. Full-turn rates were 31.38 versus 18.99 tokens/s. Time through the first token averaged 375.4 versus 57.4 ms. Lightning was faster at decode on all 18 prompts.
- Verified all 2,160 recorded decisions against Google's eager FP32 model. Audited every learned GGUF tensor against Google's checkpoint. All 30,697,345,340 values matched, including the 421 tensors that llama.cpp stores expanded to FP32. [31B results, code and receipts](cuda/gemma4-31b/RESULTS.md)

- Completed the llama.cpp comparison at 19.10 decode tokens/s on the original suite. Fourteen additional short prompts gave 39.73 for Lightning, 18.35 for vLLM and 19.04 for llama.cpp. On the 1,928-token input, the first-token times were 33.175 s, 0.743 s and 1.177 s respectively. The independent FP32 check matched all 4,320 positions across all 36 prompts. [Complete timings and decisions](cuda/gemma4-31b/RESULTS.md)

## 2026-11-26 · Qwen3.8-27B bring-up

- Released the Gemma trial on GPU 3 of the second machine and loaded the pinned upstream Qwen3.8-27B BF16 checkpoint on that RTX PRO 6000 Blackwell Server Edition. Kept the first Max-Q card on Gemma.
- Verified generation with a greedy arithmetic request. On 18 prompts, stock vLLM measured 26.91 decode tokens/s, 26.84 full-turn tokens/s and 48.4 ms mean time to first token. Reused the prompt wording and tokenized it with Qwen's tokenizer and chat template. [Configuration, architectural differences and raw timings](cuda/qwen3.8-27b/README.md)
- Completed Gemma's separate Max-Q trial of fixed layer geometry and skipping the vocabulary head on known prompt tokens. All 54 outputs and pass counts matched the baseline. Mean time to first token fell by 12.9 ms. Decode measured 34.23 versus 34.51 tokens/s. Retained the original kernel as the default. The second card's alternating trial stopped after 21 timing rows when GPU 3 moved to Qwen. [Measured results](cuda/gemma4-31b/RESULTS.md)

## 2026-11-26 · Wider Gemma and Qwen measurements

- Ran the original Gemma 31B kernel, stock vLLM and llama.cpp on 24 newly frozen prompts. Verified all 2,880 additional generated positions against eager FP32. Across the 56 short prompts, Lightning pooled 37.49 decode tokens/s, compared with 19.07 for vLLM and 19.13 for llama.cpp. The four earlier long-context runs bring the correctness total to 60 distinct prompts. [Gemma measurements](cuda/gemma4-31b/RESULTS.md#expanded-comparison-across-60-distinct-prompts)
- Extended the Qwen vLLM baseline to the same 56 short prompt texts with Qwen tokenization. Implemented a CUDA evaluator and branch commit for the three-slot gated-delta recurrence. Tested all six chain and sibling outcomes on the 400 W RTX PRO 6000 Server Edition with first-layer weights from the checkpoint. [Qwen implementation and results](cuda/qwen3.8-27b/README.md#three-slot-gated-delta-cuda-implementation)

- Built and replayed a second follower bank from 512 independent 31B teacher continuations and public assistant text. The three-slot kernel took 151 fewer passes across the 56 short prompts and improved same-session pooled decode by 3.05%. The four-slot schedule saved passes but increased total decode time. The rebuild reproduced both follower files byte for byte. CUDA disassembly matched the tested candidate and the earlier default builds for both Gemma models. [Follower trial](cuda/gemma4-31b/RESULTS.md#model-specific-guessing)
- Packed the 27B Qwen text weights using the same independently verified row codec and checked the Gemma packer refactor by rebuilding and comparing all seven Gemma files with the earlier pack. Qwen's 851 tensors occupy 37.60 GiB in the new layout. [Qwen pack](cuda/qwen3.8-27b/README.md#packed-cuda-projections)
- Ran every candidate projection, including the vocabulary head, using the shared three-slot FP32 CUDA dot product on Qwen's packed checkpoint. Four real prefixes, each evaluated as a chain and as siblings, yielded 24/24 eager argmax matches through all 64 decoder layers. The checkpoint streamed layer by layer for this correctness check. Stock vLLM remained resident on GPU 3. [Packed decoder receipts](cuda/qwen3.8-27b/receipts/packed-decoder.jsonl.gz)

## Gemma 31B clears 40 on both rounds, and Qwen runs end to end

- Integrated Google's four-layer 31B assistant into the resident Gemma kernel, sharing the verified target KV cache. The 56-prompt forward and reverse rounds pooled 54.46 and 49.68 decode tok/s. Every short request exceeded 40 and all 13,920 measured output IDs matched the independent FP32 reference, including long-context checks. [Gemma measurements](cuda/gemma4-31b/RESULTS.md#two-learned-proposals-in-the-persistent-kernel)
- Implemented resident Qwen generation with three input slots, packed FP32 projections, causal KV and indexed commits for recurrent state. Measured 42.08 decode tok/s over 56 prompts. The independent upstream FP32 decoder matched every generated token. [Qwen measurements](cuda/qwen3.8-27b/README.md#resident-persistent-generation)
- Measured the stronger vLLM baselines with learned proposals. Gemma reached 46.76 tok/s with the same Google assistant, and Qwen reached 58.04 tok/s with native MTP. Audited the local Q4 artifacts and recorded separate precision, verification and comparison recipes for mixed NVFP4 Qwen and GGUF Q4_0 Gemma. [Q4 recipe](cuda/quantized/README.md)
- Ran the resident Qwen native MTP path in forward and reverse prompt order on GPU 3 of the 400 W RTX PRO 6000 host. Across 112 requests Lightning pooled 69.93 tok/s and matched all 13,440 saved FP32 output decisions. [Native MTP comparison](cuda/qwen3.8-27b/README.md#native-mtp-in-the-persistent-kernel)

## Qwen three-bit weights on one RTX 5090

- Encoded the original Qwen BF16 text checkpoint on local GPU 0. The 10.57 GiB target pack uses 3.375 bits per matrix weight including the outlier and scale. Added direct three-bit projections and an independent Torch decoder. [Format and exact rebuild commands](cuda/qwen3.8-27b/q3/README.md)
- Compared both guess sources on 56 prompts. History guesses pooled 37.06 decode tok/s and native MTP pooled 60.26. Every MTP request exceeded 47 tok/s and both runs produced the same 6,720 IDs. [Timings](cuda/qwen3.8-27b/q3/README.md#single-card-generation)
- Verified 6,720/6,720 Q3 kernel decisions against eager FP32 using the reconstructed Q3 weights. Quantizing the model changed 821 top choices on 6,720 shared BF16 continuation prefixes. On 2,609 held-out WikiText targets, perplexity rose from 10.34 to 12.13. [Quality measurements](cuda/qwen3.8-27b/q3/README.md#model-quality)
- Timed mixed NVFP4/FP8 vLLM with native MTP on the Q3 RTX 5090. It delivered 147.79 decode tok/s against Lightning Q3 at 60.26. Profiling four Q3 prompts attributed 82.8% of decode time to the target attention and feed-forward projections before the vocabulary head. [Measurements and reproduction](cuda/qwen3.8-27b/q3/README.md#same-card-vllm-comparison-and-lightning-profile)

## Gemma NVFP4 with the assistant on one RTX 5090

Ran the same Gemma 31B compressed-tensors NVFP4 checkpoint and two-token Google assistant on local GPU 0 through both engines. Lightning’s native tensor-core kernel improved from 118.76 to 132.58 decode tok/s by placing each warp’s weight fragments together in memory. Greedy replay exposed an attention reduction-order difference. Giving candidate and committed KV rows the same reduction order yielded 135.05 tok/s. vLLM measured 166.99 tok/s over the same 56 short prompts. [Results and raw timings](cuda/gemma4-31b/RESULTS.md#nvfp4-with-the-two-token-assistant-on-rtx-5090)

### Fourth verifier position and projection profiling

Recovered the four-position verifier idea from the earlier 31B assistant trial. Adapted it to NVFP4 so the target can verify three guesses per weight read. Two assistant calls followed by a history guess reached 140.66 decode tok/s. Three assistant calls reached 147.36, with 6,720/6,720 IDs matching single-position replay in both cases. The matched three-proposal vLLM run reached 195.32 tok/s. Replayed the rebuilt kernel across the attention-window and cache boundaries and checked short-output termination in all three schedules. [Implementation, build commands and raw results](cuda/gemma4-31b/README.md#four-verifier-slots)

Instrumented the Lightning target and recorded the SM120 kernels vLLM dispatched on the same GPU. Attention output and MLP down had the largest measured differences per pass. Tried projection fusion, shared staging, weight prefetch, vectorized heads, distributed KV commits, paired output tiles and grid sizes. Recorded per-prompt timings and token equality for each completed tuning run. [Phase timings and scheduling trials](cuda/gemma4-31b/RESULTS.md#where-the-decode-time-went)

### Producer-scheduled FP4 inputs

Gave each normalized vector one packed representation shared by its consumers, had attention and the gated MLP emit the next projection’s FP4 input, and wrote speculative KV directly to the final addresses in the four-slot chain. The three-assistant decode rate rose from 147.36 to 167.85 tok/s on RTX 5090 GPU 0. All 56 prompts retained identical token IDs and pass counts. Two assistant calls and one history proposal reached 160.20. [Implementation and timing receipts](cuda/gemma4-31b/RESULTS.md#producer-scheduled-nvfp4-on-rtx-5090)

### Residual ownership by verifier position

Assigned each position's residual updates and normalization to one CUDA block, published the resulting vectors to their consumers, and tested eviction policies for streamed target weights. On the same 56-prompt suite, three assistant calls reached 185.73 decode tok/s against vLLM at 195.32. Two assistant calls plus history reached 178.01, and two assistant calls alone reached 159.37. All three matched every previous token and acceptance count. [Measured schedules](cuda/gemma4-31b/RESULTS.md#one-residual-vector-per-verifier-position)

### Fifth verifier position

Extended the linear chain to four proposed tokens with three or four Google assistant calls. All five primary and speculative positions fit in one FP4 target pass. With the fourth guess supplied by history Lightning reached 192.10 decode tok/s on the 56-prompt suite, with exactly the three learned calls used by the 195.32 tok/s vLLM baseline. With four learned proposals, Lightning reached 194.72 and vLLM reached 213.59. [Timings, pass counts and reproduction](cuda/gemma4-31b/RESULTS.md#five-verifier-positions)

### Local vocabulary scan

Kept one normalized vector per verifier position, then copied it into each block's existing scratch space once before its vocabulary scan. Four learned proposals reached 206.66 decode tok/s. Three learned proposals plus history reached 203.23, and three learned proposals alone reached 193.80. Replayed the four-assistant schedule with guessing disabled and validated the boundary cases. [Full results](cuda/gemma4-31b/RESULTS.md#block-local-vocabulary-head-inputs)

### RTX 5090 handoff after the three-proposal comparison

Saved the experimental target kernel, its measured SM120a binary, compiler recipe, per-prompt results and trial sources. The full suite reached 198.76 decode tok/s against vLLM’s 195.71 with three assistant proposals each. The checked-in source rebuilt with identical kernel instructions. The next rig can start by replaying this binary at the KV boundaries, then port register ownership and prefetch to the general verifier and test four learned proposals. [Handoff and exact commands](cuda/gemma4-31b/experiments/target-lookahead/README.md)
