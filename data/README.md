# Sample trace

`sample_trace.npz` records which experts Qwen3.8-Flash-Next Q6_K_XL used while it answered three prompts. It lets you
replay the caching policies without the 102 GB model or a GPU.

| Workload | Prompt | Tokens written | Windows |
|---|---|---:|---:|
| Coding | A Python function that lists the non-module global variables (from [Magicoder](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K)) | 1,031 | 487 |
| Prose | A short story about an astronaut who keeps a garden on a space station | 908 | 536 |
| STEM | Prove that the square root of 2 is irrational, then the same for any prime | 912 | 372 |

It holds 1,395 windows. For each: the experts used and how often, the number of tokens checked, and the model's final
hidden state, which the forecaster reads. The coding answer counts as two requests, because the server cut its reasoning
short and let the model go on in a second one.

There is **no text and there are no token ids** in the file, though hidden states can in principle reveal something about
a text. The forecaster was not trained on these prompts.

The fields are described in [`expert_forecast/trace.py`](../expert_forecast/trace.py). The trace was recorded on
23 December 2026 with the engine's own caching policy running, and converted with
[`expert_forecast/recording.py`](../expert_forecast/recording.py).
