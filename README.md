# Lightning

Lightning runs the Gemma 4 E2B text score in one persistent CUDA launch on an RTX 5090. The [CUDA implementation and rebuild guide](cuda/gemma4-e2b/README.md) cover its three-slot guessing policy, packed weights and model binding. The [same-card measurements](cuda/gemma4-e2b/RESULTS.md) include raw token IDs and timings for Lithos, llama.cpp and vLLM. The [work log](WORKLOG.md) records measured changes.
