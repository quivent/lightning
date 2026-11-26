# Gemma 4 31B results on RTX PRO 6000 Blackwell Max-Q

## Original 18 prompts

One dedicated RTX PRO 6000 Blackwell Max-Q ran each engine separately. Each engine completed three rounds on the same 18 prompts, one request at a time, with greedy sampling and 120 output tokens. Prompt lengths ranged from 7 to 48 tokens. The host measured a fresh one-token request and a fresh 120-token request for each timing. Decode throughput pools the 119 subsequent tokens per request. Full-turn throughput includes the prompt and the return of the output IDs to the caller. Model loading and warmup precede timing.

| Engine | Decode tokens/s | Full-turn tokens/s | Mean time to first token |
|---|---:|---:|---:|
| Lightning | 34.51 | 31.38 | 375.4 ms |
| vLLM 0.34.0 | 19.00 | 18.99 | 57.4 ms |
| llama.cpp BF16 | 19.10 | 18.91 | 114.6 ms |

Lightning's pooled decode gain over stock vLLM was **81.6%**. It was faster on all 18 prompts, with gains of at least 50% on 14. Across matched round numbers, the throughput ratios were 1.69×, 1.86× and 1.90×. Resampling the 18 prompt blocks gives a 95% bootstrap interval of 1.64–2.04×. The engines ran sequentially in separate sessions. This interval measures variation across prompts and does not account for differences in GPU clocks between sessions.

The independent eager FP32 check agreed with Lightning on all 2,160 next-token decisions across the 18 prompts. Guessing was enabled throughout the timed runs. Stock vLLM produced the same full 120-token sequence on nine of the 18 prompts. [Raw timings and output IDs](receipts/original.jsonl.gz) · [FP32 decisions by position](receipts/fp32.jsonl.gz)

Lightning decoded 80.7% faster than llama.cpp across the original suite. Both produced the same complete sequence on 17 of the 18 prompts.

In a separate single round, vLLM with a two-token GPU n-gram proposer reached **27.25 decode tokens/s** and **27.00 full-turn tokens/s** on the original 18 prompts. Lightning’s first round gave 35.51 and 32.29 respectively. The proposer uses matches of one to three preceding tokens. [Speculative vLLM timings](receipts/ngram.jsonl.gz)

## Additional prompts and context length

Fourteen additional short prompts gave 39.73 decode tokens/s for Lightning, 18.35 for vLLM and 19.04 for llama.cpp in one round. Full-turn throughput was 33.93, 18.34 and 18.84 tokens/s respectively. The separate four-input sweep below used a repeated passage and generated 120 tokens per request. Long prompts expose the cost of evaluating known positions three at a time. [Additional timings and output IDs](receipts/additional.jsonl.gz)

| Input tokens | Lightning first / full (s) | vLLM first / full (s) | llama.cpp first / full (s) |
|---:|---:|---:|---:|
| 128 | 2.054 / 4.140 | 0.082 / 6.982 | 0.150 / 6.391 |
| 512 | 8.351 / 10.459 | 0.215 / 6.774 | 0.340 / 6.156 |
| 1,024 | 17.118 / 20.621 | 0.361 / 6.549 | 0.635 / 6.246 |
| 1,928 | 33.175 / 35.419 | 0.743 / 6.902 | 1.177 / 6.850 |

Google's eager FP32 model matched all 4,320 Lightning decisions across the 36 distinct prompts. [FP32 decisions by position](receipts/fp32.jsonl.gz)

## What the three slots did

The follower tables and third-slot policy from the E2B trial were reused byte for byte. On one round of the original suite, 1,475 passes covered 2,557 positions. That includes 1,082 extra positions accepted from the speculative slots, with known prompt positions included in the count. The GPU evaluates all three positions against the same weight stream and commits only the verified branch's KV rows.

The launch sweep tried 64 through 188 blocks. At 168 blocks the 5,376 warps divide the model's 5,376 output rows evenly. The original packed layout at 168 blocks averaged 40.88 ms per pass in a three-prompt follow-up. A trial that transposed the packed words within each warp and distributed KV commits averaged 46.67 ms. The measured build uses the original layout. The follow-up tested the original layout first, so clock drift also contributes to this comparison. [Launch sweep](receipts/smoke.jsonl.gz) · [Layout timings](receipts/sweep.jsonl.gz)

## Precision and machine

Google's checkpoint stores all 832 learned text tensors in BF16. Lightning reconstructs their values, accumulates in FP32, and stores its KV cache in FP32. vLLM ran its native BF16 configuration. llama.cpp used its BF16 GGUF with all layers offloaded. Each learned value in that GGUF matched Google's checkpoint. The 411 matrices contain the original BF16 bits, and the 421 smaller tensors contain their exact FP32 expansions. [GGUF weight audit](receipts/weights.json) · [Build, data revisions and verification commands](README.md)

Lightning occupied about 47.4 GiB as reported by NVIDIA during the measured requests, including its CUDA context. The native text weights occupy 57.18 GiB before packing.

The rented card reported 97,887 MiB, 188 SMs, a 300 W power limit and driver 595.71.05. The kernel was compiled for SM 120 with CUDA 13.2.86 and run with CuPy 14.2.0. The independent reference used Transformers 5.22.2, PyTorch 2.14.0, eager attention and highest-precision FP32 matrix multiplication. It ran on a separate RTX 5090 with CPU weight offload. All throughput measurements used the rented 6000.

The default kernel also reproduced all 36 recorded sequences with guessing disabled. Both the 1,023-token input with four outputs and the 2,048-token input with one output passed the token and position-count checks. Device timestamps between output commits gave 66.42, 61.04, 34.42 and 50.36 decode tokens/s for the 128, 512, 1,024 and 1,928-token inputs respectively. [Guessing and boundary checks](receipts/check.jsonl.gz) · [Device timestamps](receipts/timing.jsonl.gz)

## Skipping vocabulary scoring during prefill

On the Max-Q card, a candidate using fixed 31B layer dimensions and skipping the output head wherever all three successors were already in the prompt returned the same tokens, pass counts and acceptance counts on all 54 timed requests. Mean time through the first token fell from 375.4 to 362.5 ms (3.4%). Pooled decode measured 34.23 versus the baseline's 34.51 tokens/s, and full-turn throughput measured 31.26 versus 31.38. These were separate three-round sessions. The original kernel remains the default. [Candidate timings](receipts/fixed-geometry-skip.jsonl.gz) · [Build flags](README.md)

## Expanded comparison across 60 distinct prompts

We froze 24 additional prompts before testing new kernels. Each engine generated 120 tokens per request on the same RTX PRO 6000 Max-Q, with one request at a time. The 56-prompt pool gives each distinct short prompt equal weight by using round one of the original 18, the earlier 14, and the new 24. All rates pool elapsed times. The four long-context cases are reported separately above.

| Suite | Engine | Decode tokens/s | Full-turn tokens/s | Mean first token (ms) |
|---|---|---:|---:|---:|
| New 24 | Lightning | 37.83 | 33.36 | 450.7 |
| | vLLM | 18.20 | 18.19 | 59.1 |
| | llama.cpp | 19.21 | 19.01 | 117.2 |
| All 56 short | Lightning | 37.49 | 33.15 | 446.2 |
| | vLLM | 19.07 | 19.05 | 56.3 |
| | llama.cpp | 19.13 | 18.94 | 116.8 |

The default Lightning kernel agreed with eager FP32 on all **7,200 generated token decisions across 60 distinct prompts**, including the four long inputs. [Frozen additional inputs](receipts/extended.json) · [Three-engine measurements](receipts/extended.jsonl.gz) · [Additional FP32 decisions](receipts/extended-fp32.jsonl.gz)

## Model-specific guessing

We trained an additional follower bank using public assistant messages and continuations generated for 512 separate training inputs. On the Max-Q card we alternated the original and new banks within each prompt, with one full-model request at a time and 120 output tokens. Both used the same packed weights and three-slot FP32 verifier. [Training sources and reproduction](README.md#optional-31b-follower-bank)

| Short prompts | Original decode tokens/s | New decode tokens/s | Original passes | New passes |
|---|---:|---:|---:|---:|
| Original 18 | 35.52 | 36.86 | 1,475 | 1,414 |
| Earlier additional 14 | 39.61 | 40.06 | 1,054 | 1,037 |
| Newly frozen 24 | 33.16 | 34.32 | 2,064 | 1,991 |
| **All 56** | **35.36** | **36.43** | **4,593** | **4,442** |

Across the 56 short prompts, pooled decode gained 3.05% and full-turn throughput rose from 31.24 to 32.05 tokens/s. Mean first-token latency was 475.5 ms with the original bank and 478.4 ms with the new bank. The new bank improved decode time on 36 of 56 prompts. The original bank's separate three-engine run above measured 37.49 tokens/s. The alternating trial compares the two banks under the same session's clock and temperature conditions.

A four-slot CUDA tree with a third candidate reduced pass count further, from 272 to 254 on three development prompts using the new bank. Additional per-pass work reduced pooled decode from 32.83 to 29.14 tokens/s. A separate full-model weight-layout screen tested five variants on one development input, in randomized order over four rounds. Splitting packed words into byte and nibble planes averaged 1,295 ms per request against 1,308 ms for the original representation. Cached global reads and explicit L2 prefetch measured 1,567 and 1,350 ms respectively. The main comparison uses the original three-slot weight layout. [Slot trials](receipts/development-slots.jsonl.gz) · [Memory layout trials](receipts/development-layouts.jsonl.gz)

Both banks independently matched all 7,200 stored eager FP32 decisions across all 60 prompts in the alternating trial, including inputs of 128, 512, 1,024 and 1,928 tokens. A 20,000-sample paired bootstrap over the 56 short prompts gave a 95% interval of 1.017–1.046× for the decode throughput ratio. This describes prompt variation within the measured session. [Paired timings, token IDs and FP32 checks](receipts/paired-followers.jsonl.gz)

Staging the three normalized activation vectors in 63 KiB of dynamic shared memory per block returned the same tokens and pass counts on the three development prompts. Pooled decode measured 30.80 tokens/s against 31.75 for the ordinary activation path. [Shared-memory trial](receipts/shared-activations.jsonl.gz)

The packaged runner also reproduced all 120 FP32 output IDs on the first newly frozen prompt with guessing enabled and disabled. It issued 96 passes with 56 accepted positions when guessing was enabled and 152 passes when disabled. [Runner check](receipts/follower-runner.jsonl.gz)

## Two learned proposals in the persistent kernel

The 31B target now runs Google's four-layer assistant inside the same cooperative CUDA launch. After the target commits a verified branch, the assistant reads the last accepted hidden state, the next token embedding and the target's final sliding and global KV layers. It proposes two tokens in sequence. The target scores the known input and both proposals together. A disagreement discards the unverified suffix. Both models use their original BF16 weights and FP32 arithmetic.

On the RTX PRO 6000 Max-Q, one warmup preceded two rounds of the 56 distinct short prompts. Each request generated 120 greedy tokens. The second round reversed prompt order. Four long-context checks ran between rounds. Decode throughput divides 119 tokens by the measured difference between the one-token and 120-token requests.

| Short-prompt round | Pooled decode tok/s | Slowest prompt | Median prompt | Fastest prompt | Requests over 40 |
|---|---:|---:|---:|---:|---:|
| Forward order | 54.46 | 41.24 | 55.56 | 66.89 | 56/56 |
| Reverse order | 49.68 | 40.03 | 50.07 | 58.05 | 56/56 |
| Both rounds | **51.96** | **40.03** | **52.41** | **66.89** | **112/112** |

Every generated ID matched the saved eager FP32 reference on both short rounds and all four long inputs. That covers 13,920 comparisons across 60 unique prompts. The lowest run cleared 40 by 0.03 tok/s, so these measurements establish coverage of this suite and leave little margin at its lower end. [Per-request timings and output IDs](receipts/assistant.jsonl.gz)

On the same 56 prompt IDs and Max-Q GPU, vLLM 0.34.0 with the same Google assistant and two speculative tokens measured **46.76 pooled decode tok/s** in one forward-order round. Its slowest prompt measured 37.87 and 50/56 exceeded 40. Lightning's matched forward-order round measured 54.46 tok/s, a 16.5% gain. The engines ran in separate sessions. Allowing a fourth verifier slot and a third learned proposal in a six-prompt development trial gave 60.06 versus 55.14 tok/s for three slots. The 112-request consistency measurements above use three slots. [vLLM assistant timings](receipts/vllm-assistant.jsonl.gz) · [Four-slot development timings](receipts/four-assistant-dev.jsonl.gz)

## NVFP4 with the two-token assistant on RTX 5090

Both engines ran Gemma 4 31B on physical GPU 0 of the same RTX 5090 host with the same Red Hat NVFP4 target, Google BF16 assistant, two draft tokens, 56 pretokenized prompts, and 120 greedy outputs per request. Each ran one warm, unbatched round. Pooled decode throughput uses 119 output intervals and subtracts a separate same-prompt one-token run. The final column is mean wall time for that one-token run. [Checkpoint, kernel and reproduction](README.md#nvfp4-target-with-googles-assistant-on-rtx-5090)

| Engine and weight layout | Decode tok/s | Full-turn tok/s | Min–max decode tok/s | First token, ms |
|---|---:|---:|---:|---:|
| Lightning, warp-ordered FP4 tiles | 135.05 | 115.25 | 105.14–156.09 | 160.1 |
| vLLM 0.34.0, FlashInfer CUTLASS NVFP4 | 166.99 | 146.92 | 129.06–190.92 | 104.1 |

vLLM delivered 23.7% higher pooled decode throughput. Lightning verified all three target slots with native block-scaled FP4 tensor-core instructions. Four sampled projection shapes agreed with independent NumPy dequantization and FP64 dots within 2.7×10⁻⁸ relative L2 error across 768 output values. [Lightning timings](receipts/nvfp4-assistant.jsonl.gz) · [vLLM timings](receipts/nvfp4-vllm.jsonl.gz) · [Projection checks](receipts/nvfp4-projections.jsonl) · [Verified checkpoint hashes](receipts/nvfp4-checkpoints.json)

Earlier development runs measured 118.76 tok/s with checkpoint row order and 132.58 with contiguous warp reads, an 11.6% increase with identical tokens and pass counts on all 56 prompts. Greedy replay caught a difference between speculative and ordinary attention in that earlier kernel. It added provisional KV rows to warp zero’s softmax sum, which changed the order of addition relative to the single-position target. The final kernel assigns both provisional and committed KV rows to the warp dictated by their absolute sequence position and window start, preserving the reduction order. [Row-order development timings](receipts/nvfp4-row-major.jsonl.gz) · [Tiled development timings](receipts/nvfp4-tiled.jsonl.gz)

Across the two engines, the first generated token matched on 54/56 prompts and the entire 120-token sequence matched on 3/56. The median common prefix was 11.5 generated tokens. Lightning uses FP32 KV and residual arithmetic. vLLM used its BF16 model dtype with automatic KV selection and CUDA graphs. The free-running throughputs include each engine’s realized draft acceptance on its own generated text.

Replaying each prompt with guessing disabled reproduced all 6,720 generated IDs from the assistant run. Separate tests at 1,023 and 2,048 input positions passed the same comparison and checked pass counts. [Target-only replay](receipts/nvfp4-target-replay.jsonl.gz)

## Four verifier slots on RTX 5090

The native FP4 instruction produces eight columns. The original schedule used three to score the current input and two assistant proposals. The new schedule uses a fourth column to check one more proposed token against the same weights in the same pass. It computes the additional attention position and vocabulary scores, commits the longest verified KV prefix, and feeds the last accepted hidden state to the next assistant step.

The following measurements use the same 56 prompts, a single active request, 120 greedy output IDs per prompt, the same NVFP4 checkpoint and the same BF16 assistant on RTX 5090 GPU 0. Pooled decode divides 6,664 subsequent tokens by total full-request time minus separately measured first-token time. Full turn includes prompt processing. Target passes in the table include prefill.

| Engine | Proposal sources in order | Decode tok/s | Full-turn tok/s | Mean first token (ms) | Target passes |
|---|---|---:|---:|---:|---:|
| Lightning | Assistant ×2 | 135.05 | 115.25 | 160.1 | 3,181 |
| Lightning | Assistant ×2, then history/followers | 140.66 | 122.55 | 133.2 | 2,771 |
| Lightning | Assistant ×3 | 147.36 | 127.51 | 133.5 | 2,589 |
| vLLM | Assistant ×2 | 166.99 | 146.92 | 104.1 | — |
| vLLM | Assistant ×3 | 195.32 | 167.07 | 109.0 | — |

History increased Lightning's pooled decode rate by 4.2% with the original two assistant calls. A third learned proposal raised it by 9.1% over the original. The full benchmark timed each configuration once per prompt. An eight-prompt, randomized interleaved screen also favored the third learned proposal. [History timings and IDs](receipts/nvfp4-four-history.jsonl.gz) · [Three-assistant timings and IDs](receipts/nvfp4-four-assistant.jsonl.gz) · [Matched vLLM timings and IDs](receipts/nvfp4-vllm-three.jsonl.gz)

Each four-slot Lightning schedule reproduced all 6,720 greedy IDs from the saved single-position Lightning target. The two vLLM proposal depths also returned identical IDs to each other. Across engines, 54 of 56 first IDs and three complete 120-token sequences matched. Both engines read the same checkpoint, with different arithmetic and KV precision. [Target-only reference](receipts/nvfp4-target-replay.jsonl.gz)

### Where the decode time went

With **two assistant proposals**, four matched prompts required 189 additional Lightning target passes and 182 vLLM draft verifications. A Lightning pass averaged 18.81 ms in the instrumented fused-projection kernel. vLLM's decode wall time averaged 15.24 ms per draft verification. Its counters recorded 297 accepted draft tokens. The modest difference in verification counts leaves most of the speed gap in the cost per pass.

| Target projection | Lightning phase ms/pass | vLLM GEMM ms/iteration |
|---|---:|---:|
| Q/K/V | 2.175 | 1.997 |
| Attention output | 2.172 | 1.193 |
| MLP gate/up | 5.644 | 4.829 |
| MLP down | 4.211 | 2.683 |
| **Total** | **14.202** | **10.702** |

Lightning's device timers include adjacent work and synchronization. The vLLM column sums 960 target GEMM events over four profiled decode iterations of prompt 0. Its 960 separately dispatched FP4 activation-conversion kernels added 0.367 ms per iteration. The two largest differences are attention output and MLP down. The trace shows CUTLASS SM120 warp-specialized, block-scaled TMA kernels with 384 threads per block. Lightning used 1,024 threads per resident block. These timings identify where to optimize. Isolating the effect of any single scheduling choice requires a controlled comparison. [Stage timers, speculative counters and kernel trace extract](receipts/nvfp4-decode-profile.json.gz)

Eight-prompt trials compared schedules in randomized order with resident weights. Reusing quantized activations gave 136.31 tok/s versus 134.05. Reducing the number of K partitions reached 139.20 but changed the reduction order and all eight greedy sequences. A full 56-prompt fused-projection run gave 135.08 with identical outputs. Explicit prefetch and shared activation staging each lost throughput. [Interleaved trials](receipts/nvfp4-schedule-trials.jsonl.gz)

On the four-slot assistant build, computing two output tiles per warp while preserving the K reduction order produced identical IDs on all eight tuning prompts. Applying it to the attention-output and MLP-down shapes gave 148.72 tok/s, applying it to all eligible shapes gave 149.51, and the original 168-block schedule gave 149.68. Running the same kernel with 144 and 170 blocks gave 149.04 and 149.46. These trials retained the 168-block schedule. [Paired trials](receipts/nvfp4-schedule-trials.jsonl.gz) · [Full-suite fused projection trial](receipts/nvfp4-fused-projections.jsonl.gz)

An independent replay with guessing disabled in the rebuilt four-slot runner matched all 56 measured outputs. It also verified generation across the 1,024-token attention window and at the final position of the 2,048-token cache. All 36 output-length checks passed, including a one-token prompt and responses clipped after one through five tokens. Four sampled projection shapes agreed with independent NumPy block quantization and FP64 dot products across all four columns. [Target replay and KV boundaries](receipts/nvfp4-four-target-replay.jsonl.gz) · [Short output checks](receipts/nvfp4-output-tails.jsonl.gz) · [Independent projection checks](receipts/nvfp4-four-projections.jsonl)

### Which work vLLM actually executes

In four traced decode iterations with three proposals, vLLM dispatched **960 block-scaled target GEMMs**, **288 attention kernels**, and **240 KV cache write kernels**. Those attention calls account for 60 target layers and three passes through all four assistant layers per iteration. At two proposals the count was 272, precisely one fewer assistant pass per iteration. The KV write count stays at 60 per iteration because the assistant reads the target KV. The 31B target has zero KV-shared layers and the assistant has four. [Both traces, including every CUDA kernel name and duration](receipts/nvfp4-device-events.json.gz)

The installed vLLM 0.34.0 GPU runner selects the verification positions before the target vocabulary projection. In speculative decode it selects one bonus position plus each proposed position. The assistant's `use_ordered_embeddings` is false in this checkpoint, which selects its dense vocabulary path. The comparison disabled prefix caching and used one active sequence. Prefill and decode have separate timing columns above.

Across the four acceptance-counter prompts, Lightning's original four-slot kernel needed 152 additional target passes, compared with 146 verification rounds in vLLM. vLLM accepted 337 of 438 proposed tokens. Lightning's instrumented pass took 20.92 ms and vLLM's corresponding wall time was 15.99 ms per round. Its four target matrix projections summed to 10.71 ms per iteration, almost the same as with two proposals. Lightning's four projection phases took 15.55 ms per pass. This comparison motivated changing how Lightning supplies inputs to those operations. [Three-proposal counters and phase trace](receipts/nvfp4-three-decode-profile.json.gz)

## Producer-scheduled NVFP4 on RTX 5090

The score knows the producer, consumers and lifetime of each activation. The previous NVFP4 projection quantized its input independently in every resident block. With 168 blocks, one 16-value activation group could be converted 168 times for one projection, then converted again for another projection consuming the same normalized vector.

- The resident grid now shares one packed vector for Q/K/V and one for gate/up. The score partitions the 16-value groups across blocks. Each group is prepared once.
- Attention emits the output projection's FP4 values and block scales as it finishes each head. The gated MLP emits the down projection's packed input while its output tile is still on chip. The next projection consumes the published values after the score's existing grid synchronization.
- With four linear verifier positions, a proposed token has exactly one possible KV address. Its block writes K and V there immediately. The verified sequence length controls visibility, and the next pass overwrites any rejected suffix. The three-slot branching schedule retains its separate candidate KV rows.

In the eight-prompt screen, preparing inputs once for the entire grid reached 166.79 tok/s versus 150.65 for the original four-slot schedule. Direct KV placement alone reached 152.27 versus 149.85. Combining both reached 166.29 across all 56 prompts. Emitting packed data at both producers raised the final full-suite rate to 167.85. A two-stage asynchronous bulk-copy trial passed the independent projection checks but delivered 113.37 against 134.41 on the original three-slot schedule. [Controlled schedule trials](receipts/nvfp4-score-trials.jsonl.gz) · [Intermediate full-suite run](receipts/nvfp4-score-intermediate.jsonl.gz) · [Experiment sources](receipts/nvfp4-schedule-sources.tar.gz)

| Proposal sources | Previous Lightning decode tok/s | Producer-scheduled decode tok/s | Full-turn tok/s | Target passes including prefill |
|---|---:|---:|---:|---:|
| Google assistant ×2 | 135.05 | 146.93 | 125.59 | 3,181 |
| Google assistant ×2, then history | 140.66 | 160.20 | 140.22 | 2,771 |
| Google assistant ×3 | 147.36 | 167.85 | 146.02 | 2,589 |

Each schedule returned all 6,720 saved target-only IDs and exactly the same pass and acceptance counts per prompt as its previous implementation. With three assistant calls the scheduling change improved decode by 13.9%. The matched vLLM result was 195.32 decode tok/s. [Two-assistant timings](receipts/nvfp4-score-default.jsonl.gz) · [Two assistant plus history](receipts/nvfp4-score-history.jsonl.gz) · [Three-assistant timings](receipts/nvfp4-score-assistant.jsonl.gz) · [Projection checks against FP64](receipts/nvfp4-score-projections.jsonl.gz)

A rebuilt three-assistant kernel matched its own target-only replay on all 56 requests and at the 1,024-token window and 2,048-token cache boundaries. All 36 short-output checks across the three schedules matched. On the same four profiled requests the three-assistant pass fell from 20.92 to 18.46 ms, with the MLP down phase falling from 4.72 to 3.49 ms. [Independent replay](receipts/nvfp4-score-verify.jsonl.gz) · [Output-length checks](receipts/nvfp4-score-tails.jsonl.gz) · [Phase timers](receipts/nvfp4-score-phases.jsonl.gz)

## One residual vector per verifier position

Every resident block previously maintained a copy of every position’s residual vector and repeated its RMS reductions. Lightning now assigns each verifier position to one block. That block updates the residual and emits its packed normalized activation for all downstream matrix tiles. The last normalization publishes one FP32 vector per position to the vocabulary head and the assistant. The reduction order is unchanged. Weight fragment loads use an L1 eviction hint because each fragment is consumed once per pass.

| Proposal sources | Previous decode tok/s | New decode tok/s | Full-turn tok/s | Mean first token (ms) |
|---|---:|---:|---:|---:|
| Google assistant ×2 | 146.93 | 159.37 | 137.29 | 127.39 |
| Google assistant ×2, then history | 160.20 | 178.01 | 157.25 | 94.59 |
| Google assistant ×3 | 167.85 | 185.73 | 163.21 | 94.52 |

All three configurations reproduced every token ID and every pass count from the preceding 56-prompt runs. With three assistant calls in both engines, Lightning was 4.9% below vLLM’s 195.32 decode tok/s. At two assistant calls each, Lightning with an additional history candidate was 6.6% above vLLM’s 166.99. This latter comparison gives Lightning one extra verification position. [Two-assistant results](receipts/nvfp4-residual-default.jsonl.gz) · [Two assistant plus history](receipts/nvfp4-residual-history.jsonl.gz) · [Three-assistant results](receipts/nvfp4-residual-assistant.jsonl.gz)

In an eight-prompt interleaved screen, one owner per position raised pooled decode from 170.96 to 187.66 tok/s. Four and sixteen copies yielded 187.61 and 187.29. In a second interleaved screen the L1 eviction hint raised the single-owner schedule from 187.91 to 190.17. Fusing the gate and up projections and replacing the existing barriers with cooperative-grid synchronization each failed to improve its paired baseline. [Interleaved runs and token IDs](receipts/nvfp4-residual-schedules.jsonl.gz) · [Projection reference checks](receipts/nvfp4-residual-projections.jsonl.gz)

The three-assistant residual-owner run also passed an independent single-position replay on all 56 prompts and both KV boundaries, plus all 36 short-response termination checks across the three schedules. The four-prompt average fell from 18.46 to 16.67 ms per pass at 152 passes. The attention-output and down phases measured 1.35 and 2.69 ms. The vocabulary-head phase rose from 1.82 to 2.53 ms. [Replay](receipts/nvfp4-residual-verify.jsonl.gz) · [Response lengths](receipts/nvfp4-residual-tails.jsonl.gz) · [Device timers](receipts/nvfp4-residual-phases.jsonl.gz) · [As-run schedule sources](receipts/nvfp4-residual-sources.tar.gz)

## Five verifier positions

The same FP4 matrix instruction can score a fifth position from a fourth proposal. The first three proposals come from Google's assistant. The fourth can come from the history/follower lookup or another assistant call. To fit the extra position, the persistent block reuses shared memory across target projection reduction, candidate KV attention, and the assistant's attention scores, which execute in separate phases.

| Lightning proposal sources | Decode tok/s | Full-turn tok/s | Mean first token (ms) | Target passes including prefill |
|---|---:|---:|---:|---:|
| Assistant ×3 | 185.73 | 163.21 | 94.52 | 2,589 |
| Assistant ×3, then history | 192.10 | 171.72 | 79.33 | 2,335 |
| Assistant ×4 | 194.72 | 173.78 | 79.40 | 2,231 |

Both five-position schedules reproduced all 6,720 saved Lightning target-only IDs. At three learned proposals per engine, Lightning with an additional history candidate measured 192.10 decode tok/s against vLLM's 195.32, and 171.72 full-turn tok/s against 167.07. [History run](receipts/nvfp4-five-history.jsonl.gz) · [Four learned proposals](receipts/nvfp4-five-assistant.jsonl.gz) · [Projection checks](receipts/nvfp4-five-projections.jsonl.gz) · [Interleaved trials](receipts/nvfp4-depth-schedules.jsonl.gz)

The four-assistant kernel independently replayed every saved continuation with guessing disabled. It also verified the sliding-window boundary with a 1,023-token prompt and four outputs and the cache limit with a 2,048-token prompt and one output. All token IDs and pass counts agreed. [Five-position replay](receipts/nvfp4-five-target-replay.jsonl.gz)

At four Google assistant proposals per cycle, vLLM measured **213.59 decode tok/s**, **180.19 full-turn tok/s** and **108.84 ms** mean first-token time. It reproduced 56/56 complete sequences from its three-assistant run. Both engines used the same NVFP4 target and BF16 assistant. Across engines, 3/56 complete greedy sequences matched. [Matched four-assistant vLLM timings and token IDs](receipts/nvfp4-vllm-four.jsonl.gz)

## Block-local vocabulary head inputs

One block per verifier position still owns the residual and performs its final normalization. Once that vector is available to the whole grid, each block copies it into its existing private scratch area for the vocabulary scan. The scan reuses that copy across the block’s assigned rows of the 262,144-token vocabulary. The assistant continues to read the normalized vector published by the owner.

An eight-prompt interleaved trial with four assistant proposals measured 199.73 decode tok/s with one shared input address and 211.27 with a copy per block. Unrolling the head loop alone gave 199.73, and changing the embedding load’s L1 eviction priority gave 199.72. Combining unrolling with a private copy gave 211.32. The implementation retains the private copy and the original loop. All 40 trial outputs matched the target-only IDs. [Interleaved head trials](receipts/nvfp4-head-trials.jsonl.gz)

| Lightning proposal sources | Decode tok/s | Full-turn tok/s | Mean first token (ms) |
|---|---:|---:|---:|
| [Assistant ×2](receipts/nvfp4-private-head-default.jsonl.gz) | 164.85 | 141.39 | 126.86 |
| [Assistant ×2, then history](receipts/nvfp4-private-head-history.jsonl.gz) | 186.01 | 163.58 | 93.84 |
| [Assistant ×3](receipts/nvfp4-private-head-assistant.jsonl.gz) | 193.80 | 169.53 | 93.80 |
| [Assistant ×3, then history](receipts/nvfp4-private-head-assistant-history.jsonl.gz) | 203.23 | 180.74 | 78.40 |
| [Assistant ×4](receipts/nvfp4-private-head-assistant-assistant.jsonl.gz) | 206.66 | 183.43 | 78.36 |

The three-assistant profile measured 15.97 ms per pass. The head phase fell from 2.53 to 1.83 ms. All five schedules retained the exact saved IDs, pass counts and acceptance counts on every prompt. The four-assistant kernel independently replayed all 56 outputs and both KV boundaries. The five schedules also passed 60 short-response tests. [Device phase timing](receipts/nvfp4-private-head-phases.jsonl.gz) · [Target-only replay](receipts/nvfp4-private-head-verify.jsonl.gz) · [Output lengths](receipts/nvfp4-private-head-tails.jsonl.gz)

Repeating the three-assistant comparison in fresh processes on GPU 0 gave 195.71 decode tok/s for vLLM and 193.94 for Lightning. Their full-turn rates were 168.32 and 169.63, respectively. Each engine reproduced its first run's 56 output sequences. [vLLM repeat](receipts/nvfp4-vllm3-repeat.jsonl.gz) · [Lightning repeat](receipts/nvfp4-lightning3-repeat.jsonl.gz)

## Target residuals in registers and next-projection prefetch

On one RTX 5090, both engines used the same Gemma 4 31B NVFP4 target checkpoint and three proposals from the Google BF16 assistant. Each row is a warm, single-request run over the same 56 prompts with 120 greedy output tokens each. Decode throughput pools the 6,664 tokens after the first token of each request. Full-turn throughput includes all 6,720 tokens and prompt processing.

| Engine and run | Decode tok/s | Full-turn tok/s |
|---|---:|---:|
| [Lightning before the target changes](receipts/nvfp4-lightning3-repeat.jsonl.gz) | 193.94 | 169.63 |
| [Lightning experimental target kernel](receipts/nvfp4-target-lookahead.jsonl.gz) | **198.76** | **174.18** |
| [vLLM repeat](receipts/nvfp4-vllm3-repeat.jsonl.gz) | 195.71 | 168.32 |

The score identifies the owner of each verifier position’s residual and the next consumer of each activation. The owner retains the residual in thread registers across layers. Ahead of the attention output, gate and down projections and the next layer’s query projection, warps request the first tile of target weights and scales in L2 while the input is still being prepared. The experimental kernel also specializes the model geometry.

In an interleaved eight-prompt screen, the starting kernel measured 197.36 decode tok/s, register ownership alone 201.53, adding prefetch 202.64, and adding fixed geometry 203.58. A separate screen that computed only the final layer’s KV for known prompt positions reduced mean first-token time from 112.3 to 110.7 ms, with essentially the same decode rate. That change is separate from the 198.76 result. [Trial data](receipts/nvfp4-target-lookahead-trials.jsonl.gz) · [Trial sources and compiler logs](receipts/nvfp4-target-lookahead-trial-sources.tar.gz)

The full run led the vLLM repeat by 1.56% in decode and 3.48% in full-turn throughput. Every Lightning prompt retained the previous run’s pass and acceptance counts, totaling 2,589 target passes. All 6,720 IDs matched saved Lightning target-only replay. Across engines, 54/56 first IDs and 3/56 full continuations matched. The new kernel has one full-suite timing run. The four-proposal vLLM result of 213.59 remains a separate benchmark. [Saved target-only replay](receipts/nvfp4-private-head-verify.jsonl.gz) · [Exact kernel, binary and restart instructions](experiments/target-lookahead/README.md)
