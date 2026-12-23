# Model card: `qwen3.8-flash-next-q6_k_xl.seccf2.bin`

A 2.5M-parameter network that forecasts which experts of **Qwen3.8-Flash-Next, Q6_K_XL**, will be used in the next 64
verify windows. It is the model behind every "forecast" number in the README.

| | |
|---|---|
| Size | 2,504,628 trained parameters, 10.1 MB, float32 |
| Output | For each of 24,576 experts: the expected number of windows that use it in the ranges t+1, t+2–4, t+5–16, t+17–64 |
| Input | Past expert use, the language model's final hidden state (2,560 numbers), request boundaries |
| Training data | 6.30M windows of recorded expert use: coding-agent sessions (my own and SWE-bench tasks), other coding prompts, prose, STEM |
| Training | 68,000 steps, AdamW, 3.3 hours on one RTX 3090; best checkpoint at step 64,000 |
| Validation loss | 0.1207 (mean over five workloads) |
| Swap settings stored in the file | R4 weight 0, smallest gain 0.05 ms, cost of a miss 0.107 ms |
| Format | SECCF2, see [`expert_forecast/modelfile.py`](../expert_forecast/modelfile.py). Every tensor has its own SHA-256 |

**It works for this language model only.** The network has a learned vector for each expert, so another model, and
probably another quantization with different routing, needs its own recordings and training.

**What it contains about the training text.** Only the weights above. No text, tokens or recordings are stored. I have
not tested whether anything about the training text could be recovered from them.

**What it does not do.** It never changes which experts the language model uses. It only decides which ones wait in GPU
memory.
