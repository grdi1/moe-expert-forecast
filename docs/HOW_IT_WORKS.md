# How it works

## The problem

A Mixture-of-Experts (MoE) model has many small networks, the experts, and uses only a few of them for each token.
Qwen3.8-Flash-Next has 48 layers with 512 experts each: 24,576 in all, about 102 GB at this quality (Q6_K_XL; sizes here
are counted as memory is, 1 GB = 2^30 bytes). Two 24 GB graphics cards hold about a third of them. The rest stay in RAM.

An expert that is needed but not on a GPU is a **miss**. Either the CPU computes it from RAM, or the GPU first reads it
over the slow link to RAM; the engine splits the misses between the two. Each costs 0.1 to 0.2 ms, and a step of the
model has around 126 of them, so they are a large part of its 45 ms.

Which experts to keep on the GPU is therefore a caching problem. The usual answer is to keep what was used most
recently. That works, but it reacts only after the text has moved on.

## Time is counted in windows

The engine guesses a few tokens ahead with a small draft head, then checks them all in one pass of the full model
(speculative decoding). One such pass is a **window**. It yields about 2.1 tokens.

After window *t*, the forecaster predicts for every expert how many of the coming windows will use it:

| Range | Windows | What it can be used for |
|---|---|---|
| R1 | t+1 | Nothing: a copy started now arrives after it |
| R2 | t+2 to t+4 | Partly too early; no measurable gain with this forecaster |
| **R3** | t+5 to t+16 | **What the swaps are chosen by** |
| R4 | t+17 to t+64 | Trained along; its weight in the final setting is 0 |

## The forecaster

```
score(expert, range) = small network(history of the expert, text match, shared signals)
                     + text match
                     + how popular the expert is in general
```

- **History of the expert.** Five moving averages of its past use, how long ago it was last used, its share of the last
  window, and its place in a fixed popularity list. How fast the averages forget is learned for each layer.
- **Text match.** The language model's own hidden state describes the current text in 2,560 numbers. It is projected to
  64 numbers and compared with a learned vector for each expert.
- **Shared signals.** How far the hidden state has moved from its own running averages (a change of topic), and how long
  ago the request began. The hidden state also rescales the first layer of the small network (FiLM).

The training target is the share of windows in each range that used the expert, with a cross-entropy loss. R3 and R4
count four times as much as R1 and R2.

The code is short: [`history.py`](../expert_forecast/history.py), [`forecaster.py`](../expert_forecast/forecaster.py) (NumPy),
[`net.py`](../expert_forecast/net.py) (PyTorch).

## From forecast to swaps

After every window, [`controller.py`](../expert_forecast/controller.py):

1. values each expert at *expected uses in R3 × time lost per miss*,
2. pairs the best expert that is in RAM with the worst one on the GPU, then the second best, and so on,
3. stops when a swap would gain less than 0.05 ms, or after 96 swaps.

An expert may replace one from any other layer on the same card. The engine's own policy swaps within a layer only.

## Making it cheap enough to pay off

A better choice is worth nothing if choosing or copying costs more than it saves. Four things mattered:

- **The choice never holds up the text.** Forecast and selection run on their own thread and on the GPU while the engine
  prepares the next guesses. The main thread waits 0.02 ms per window.
- **Evicted experts are not copied back.** Every expert also has a permanent copy in RAM (the engine calls this the
  *arena*), so an evicted one is simply overwritten. The engine had this for one GPU; I extended it to two.
- **Many small rounds.** Up to 96 swaps after every window work better than 384 after every fourth. This helps the
  engine's own rule as well, so the fair comparison gives it the same rhythm ([results](RESULTS.md)).
- **Safe hand-over.** An evicted expert is marked as missing before its place is overwritten. A new one is used only
  after its copy is complete.

## Does it change the output?

**The forecaster never touches the model's choices.** Routing, probabilities, sampling and the checking of guessed
tokens are all untouched. It decides where an expert is computed, not which one or with what weights.

**The last digits can differ,** because the CPU and the GPU round differently. Both use the same weights, but for this
format they compress the inputs of an expert to 8 bits in blocks of 256 values on the CPU and 32 on the GPU. So an
expert's result depends very slightly on where it ran. The unmodified engine has the same property with its own cache,
and I expect no systematic effect on quality, but I have not measured one.

**One engine option does change the output.** `STRATA_ROUTE_TAIL_SKIP`, on by default in the engine, skips some missing
experts of low weight to save time. All measurements here have it switched off (`STRATA_ROUTE_TAIL_SKIP=0`,
`STRATA_ROUTE_PRIOR=0`).
