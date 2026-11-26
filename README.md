# Lightning

Lightning runs Gemma 4 E2B and dense 31B text generation in one persistent CUDA kernel per request. Both use losslessly stored BF16 weights, FP32 computation and the Lithos score's three-slot guessing schedule.

With Google's two-token assistant inside the same persistent launch, Gemma 4 31B pooled **51.96 decode tokens/s** on the 300 W Max-Q. All **112/112 short requests** cleared 40 across two rounds of 56 prompts. The slowest measured 40.03. All short and long outputs matched eager FP32. [Per-round results](cuda/gemma4-31b/RESULTS.md#two-learned-proposals-in-the-persistent-kernel)

On one **RTX PRO 6000 Blackwell Max-Q**, Gemma 4 31B reached **34.51 decode tokens/s** against **19.00 for stock vLLM**, an **81.6% gain** across 18 short prompts and three repetitions. Including prompt processing, the rates were 31.38 and 18.99 tokens/s. vLLM delivered the first token sooner, averaging 57 ms against Lightning's 375 ms. [31B results and raw timings](cuda/gemma4-31b/RESULTS.md) · [31B implementation and rebuild](cuda/gemma4-31b/README.md)

The wider single-round Gemma 31B comparison covers 56 distinct short prompts. Lightning pooled **37.49 decode tokens/s**, vLLM 19.07 and llama.cpp 19.13. All 7,200 generated token decisions across those prompts and four long-context cases matched eager FP32. [Expanded results](cuda/gemma4-31b/RESULTS.md#expanded-comparison-across-60-distinct-prompts)

A second guess table learned from separate 31B training continuations reduced passes from 4,593 to 4,442 over the 56 short prompts. Alternating both kernels in one session gave **36.43 versus 35.36 decode tokens/s**. [31B guessing experiment](cuda/gemma4-31b/RESULTS.md#model-specific-guessing)

## Gemma 4 E2B on RTX 5090

On one RTX 5090 the E2B model reached **411.64 decode tokens/s**, against **253.34 for stock vLLM** on the same card. The 62.5% gain covers 18 prompts, five repetitions, one request at a time and 120 greedy output tokens per request. [Full results and raw timings](cuda/gemma4-e2b/RESULTS.md)

| Same-card measurement | Lightning | vLLM BF16 |
|---|---:|---:|
| Decode throughput | 411.64 tok/s | 253.34 tok/s |
| Full-turn throughput, including the prompt | 377.81 tok/s | 241.45 tok/s |
| Mean time through the first token | 28.54 ms | 27.28 ms |

Fourteen additional short prompts gave **404.91 versus 252.44 decode tokens/s**, a 60.4% gain. Prompt length matters. On a constructed 1,928-token input, Lightning took 2.86 seconds through the first output and vLLM took 57 ms. The persistent kernel advances through known prompt tokens with the same three slots it uses for generation. [Short prompts and context-length sweep](cuda/gemma4-e2b/RESULTS.md)

## How the score runs on CUDA

The score describes both the operations and their schedule. This handwritten CUDA implementation follows the earlier Metal realization. The host binds the model and launches a cooperative grid once per turn. The grid carries the residuals, attention state and token history through all 35 layers and across generated tokens. [Lithos score](reference/gemma4-e2b/gemma4_e2b_persistent_kernel.ls) · [CUDA kernel](cuda/gemma4-e2b/kernel.cu)

1. **Get more positions from one weight read.** One slot holds the known token. Two slots try continuations from the prompt, prior text and counted follower tables. The third-slot policy chooses between an alternate next token and a continuation of the first guess. The kernel reads a packed weight once and applies it to all three positions. It commits a guessed slot and its cached keys and values only when the model verifies the token. On the original suite, 1,597 passes covered 2,557 positions, including known prompt positions.
2. **Run independent attention jobs together.** Eight heads at each of three positions give 24 jobs. A block prepares the query, key and value it needs, then computes attention. The two head widths have specialized loops, and all layers reuse the rotary coefficients for that pass. This removed a grid-wide wait per layer and brought standalone decode to 354.20 tok/s.
3. **Keep activations available while weights stream past.** The CUDA streaming-load hint gives the large packed weight reads lower cache retention priority. K/V and feed-forward gate/up projections reuse the same loaded inputs. Blocks publish completed rows through a device-scope counter and read the preceding stage’s rows directly from alternating buffers. With the same guesses and FP32 normalization order, the final implementation reached **402.27 tok/s standalone** and **411.64 tok/s paired with vLLM**. [Implementation history](WORKLOG.md) · [Rebuild and benchmark commands](cuda/gemma4-e2b/README.md)

## How we checked it

We fed the recorded prefixes through Google’s checkpoint independently, using Hugging Face eager attention and FP32 arithmetic. **All 4,320 next-token argmax decisions matched Lightning**, covering all 120 positions on each of 36 prompts. Guessing on and off also agreed on all 36 trajectories. The original 2,160 output IDs matched the saved Metal runs. [FP32 verifier](cuda/gemma4-e2b/verify_fp32.py) · [Per-position decisions](cuda/gemma4-e2b/receipts/stream-fp32.jsonl.gz)

The checks cover the 512-position window boundary, the full 2,048-position cache, small grids and vocabulary endpoints. An instrumented build measured the interval between output commits inside the kernel. On the original suite, it gave 397.11 tok/s versus 397.19 from subtracting a one-token run on the same device. The comparison report includes llama.cpp, vLLM with a two-token GPU n-gram proposer, the first disagreements between engines, and focused CUDA sanitizer checks. [Verification results](cuda/gemma4-e2b/RESULTS.md)

## Qwen3.8-27B

With native MTP, Lightning pooled **69.93 decode tok/s** against **58.04 for vLLM with native MTP**. All 112 Lightning requests cleared 56 tok/s and matched the saved eager FP32 outputs. [Measured results](cuda/qwen3.8-27b/README.md#native-mtp-in-the-persistent-kernel)

The resident Qwen3.8-27B persistent kernel reached **42.08 decode tokens/s** against **26.16** for stock vLLM across 56 short prompts on a 400 W RTX PRO 6000 Server Edition. It matched **6,720/6,720** eager FP32 predictions. The lossless text pack occupies 37.60 GiB. [Implementation, reproduction and timings](cuda/qwen3.8-27b/README.md#resident-persistent-generation)

The custom three-bit Qwen target occupies **10.57 GiB**. On one RTX 5090 it delivered **60.26 decode tok/s** with native MTP over 56 prompts. Independent Q3 replay matched every generated token. Against the original BF16 weights, sample WikiText perplexity increased from 10.34 to 12.13. [Three-bit implementation, throughput and quality](cuda/qwen3.8-27b/q3/README.md)

## Four-bit checkpoints

The Qwen mixed-NVFP4 and Gemma GGUF Q4_0 paths each have a separate recipe covering weight formats, cache precision, greedy correctness and the same 56-prompt comparison. [Q4 port and benchmark recipe](cuda/quantized/README.md)

On one RTX 5090, Gemma 4 31B NVFP4 reached **206.66 decode tok/s in Lightning** and **213.59 in vLLM** with four proposals from the same Google BF16 assistant across 56 prompts. With three assistant calls, Lightning reached **203.23** by adding a history guess and **193.80** with the assistant alone. vLLM measured **195.32** with three proposals. All five Lightning schedules reproduced the 6,720 saved target-only IDs. [Benchmarks and verification](cuda/gemma4-31b/RESULTS.md#block-local-vocabulary-head-inputs)

With exactly three learned proposals on the same 5090, the experimental Gemma target kernel reached **198.76 decode tok/s**, compared with **195.71 for vLLM**. Full-turn throughput was **174.18 vs 168.32 tok/s**. The change kept residuals in registers and prefetched the next projection’s weights. All 6,720 output IDs matched Lightning’s saved target-only replay. [Code, benchmark receipts and handoff](cuda/gemma4-31b/RESULTS.md#target-residuals-in-registers-and-next-projection-prefetch)
