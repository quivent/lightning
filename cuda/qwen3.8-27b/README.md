# Qwen3.8-27B on RTX PRO 6000 Blackwell Server Edition

This is the stock vLLM BF16 baseline for the Qwen port. The source checkpoint is `Qwen/Qwen3.8-27B` at revision `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c`. The server uses the text decoder on a single 96 GB RTX PRO 6000 Blackwell Server Edition. It serves one sequence at a time with a 2,048-token context, greedy requests and prefix caching disabled.

## First measurement

One warm round of 18 prompts on the 400 W Server Edition card gave **26.91 decode tokens/s**, **26.84 full-turn tokens/s** and **48.4 ms mean time through the first token**. Each request generated 120 tokens. This establishes the comparison point for a future Lightning implementation of Qwen. [Timings and Qwen token IDs](receipts/vllm.jsonl.gz)

The service loaded the BF16 text weights in 50.13 GiB according to vLLM. Its index contains 851 main decoder and output tensors with 26,895,998,464 BF16 values. The separate vision and MTP tensors are itemized in the audit. [Checkpoint inventory](receipts/weights.json)

## Decoder layout

The 64-layer text decoder has a hidden width of 5,120 and a feed-forward width of 17,408. Every fourth layer uses full attention, with 24 query heads, four KV heads and a head dimension of 256. The intervening 48 layers use gated delta networks. Each has a width-four causal convolution, 16 key heads and 48 value heads with 128 dimensions per head. The checkpoint also specifies one multi-token prediction layer. The baseline uses ordinary autoregressive decoding.

For a three-slot Lightning implementation, the full-attention layers need KV commits as in Gemma. In a linear-attention layer, each hypothetical continuation also changes the convolution history and recurrent matrix state. A sibling guess must start from the same parent state. A chained guess must see its predecessor's update. Committed state must follow the verified branch.

## Reproduce the baseline

Use vLLM 0.34.0. Set `CUDA_VISIBLE_DEVICES` to the chosen device's UUID. The measured service bound to loopback. Run the benchmark from a second shell once the service is ready.

```sh
Q=/workspace/qwen3.8-27b-lightning
hf download Qwen/Qwen3.8-27B --revision e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c --local-dir "$Q/model"
OMP_NUM_THREADS=4 vllm serve "$Q/model" --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port 17492 --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --no-enable-prefix-caching --gpu-memory-utilization 0.76
python cuda/qwen3.8-27b/benchmark.py "$Q/baseline.jsonl"
```

The harness uses the wording of the 18 original Gemma prompts. It tokenizes raw completions using Qwen's tokenizer and renders chat prompts with Qwen's own template with thinking disabled. After a warmup, it times separate one-token and 120-token requests over loopback and stores the input and output IDs. Pooled decode throughput divides 119 tokens per request by the summed difference in request durations. Full-turn throughput includes prompt processing.
