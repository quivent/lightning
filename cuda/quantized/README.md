# Running the experiment with four-bit checkpoints

The persistent launch, three-position verifier, branch acceptance and cache commits can carry over to a quantized target. The existing projection kernel decodes a lossless representation of BF16 weights. A Q4 implementation needs the checkpoint's actual matrix format, activation rules and cache configuration. A different target can choose different tokens from BF16, which also changes how often the assistant's guesses succeed.

## Qwen3.8-27B mixed NVFP4

The local three-shard Qwen export comes from upstream revision `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c`, the same source as the BF16 experiment. Its conversion manifest specifies 193 NVFP4 weight groups covering the MLPs and vocabulary head, dynamic NVFP4 activations and a group size of 16. Another 208 projections use FP8. The native MTP tensors retain their BF16 source values. The artifact has 21,921,428,072 indexed payload bytes. Its existing qualification used four GB300s and SGLang with FP8 E4M3 KV, uncalibrated scales of 1.0. That qualification measures a separate machine and runtime.

1. **Pin the artifact.** Record the three shard hashes, tokenizer, source revision, conversion manifest and runtime version. Read the per-projection assignments from `hf_quant_config.json`. Preserve the MTP tensors, scales and unquantized vectors.
2. **Establish a one-GPU Q4 reference.** Load the identical export on the chosen RTX PRO 6000. Record the resolved activation, KV and recurrent-state dtypes. Run the existing 56 Qwen tokenized prompts in greedy mode with fresh request state and 120 outputs. Capture MTP off and two-token MTP on separately. If the runtime cannot execute the specified mixed format on that card, record the unsupported operation before publishing a comparison.
3. **Port the projections.** Dispatch each role to its declared NVFP4, FP8 or BF16 path. Honor dynamic activation quantization, grouping and all weight, input and output scales in the mixed export. Read the tied-in base embedding and vocabulary-head roles separately when running the BF16 MTP layer. Keep one committed recurrent-state bank and three provisional banks. Advance only through verified inputs.
4. **Check the quantized target.** Use independent one-layer outputs for an MLP, attention projection, gated-delta transition and vocabulary head. Replay every produced prefix through the same quantized reference, reporting argmax disagreements and top-two margins. Compare the Lightning Q4 target with guessing enabled and disabled. Report BF16-versus-Q4 output drift separately.
5. **Measure consistency.** Use one warmup, then the frozen 56 prompts forward and reversed. Record per-prompt first-token and full-request times, accepted positions and passes. Report pooled decode and full-turn rates, the slowest observation, median and number above 40. Keep the card, power limit, prompt IDs and cache settings matched for both engines. A separate FP32-KV experiment can isolate the effect of weight quantization.

## Gemma 4 31B GGUF Q4_0

The local `gemma-4-31B-it-Q4_0.gguf` inventory has 410 Q4_0 tensors, one Q8_0 tensor and 422 F32 tensors. Profile the role of each tensor from its header. GGUF Q4_0 and Qwen NVFP4 require separate readers and projection kernels.

Use llama.cpp on the identical GGUF as the first comparison. Port the Q4_0 and Q8_0 block decoders and preserve F32 tensors. For a weight-only experiment, keep Lightning activations, accumulation and KV in FP32 and record the arithmetic used by llama.cpp. Validate sampled decoded blocks against the independent GGUF reader, then compare complete greedy trajectories, including guessing on and off. The BF16 assistant can propose for this target. Its acceptance rate and the target's output IDs need fresh measurements.

The measured BF16 results are recorded separately. Q4 Lightning throughput on either model remains unmeasured. [Gemma BF16 results](../gemma4-31b/RESULTS.md) · [Qwen BF16 results](../qwen3.8-27b/README.md#resident-persistent-generation)
