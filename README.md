# Expert forecasting for Mixture-of-Experts models

**I trained a small neural network that predicts which parts of a large language model will be needed next. On two 24 GB
graphics cards, the model writes 8% faster with it than with the engine's own caching rule after I tuned that rule, and
15% faster than with the rule's default settings.**

The language model here has 102 GB of parts that take turns, and two 24 GB graphics cards hold a third of them. The
rest wait in ordinary memory, and every part that is needed but not on a card slows the text down. My
forecaster reads how the text is going and predicts which parts will be needed over the next hundred or so tokens, so
they can be moved to the cards in time. It runs in C++ and CUDA, while the model writes, inside a fork of the
[Strata](https://github.com/Niko1221/Strata) inference engine.

![Speed on one and two cards](docs/figures/speed.png)

This repository holds the readable version: the forecaster, its training, the swap logic, a cache simulator, the
trained model and a short real recording to try it on. The engine changes are in the fork: **[strata-expert-forecast](https://github.com/grdi1/strata-expert-forecast)**.

## How it works

![The loop that runs once per window](docs/figures/loop.svg)

Mixture-of-Experts models consist of many small networks, the experts, and use only a few for each token. This one
([Qwen3.8-Flash-Next](models/README.md)) has 24,576. The engine used to keep the most recently used experts on the
cards. The forecaster instead combines three things:

- **the past use of each expert**, with averages that forget at learned speeds,
- **the model's own hidden state**, which says what the text is about right now,
- **signs of a change of topic**, when past use stops being a good guide.

[How it works](docs/HOW_IT_WORKS.md) explains the rest in two pages, including what can and cannot change in the
model's output.

## Results

Each row adds one change to the row above. Two cards, mean of 3 starts (6 for the last row):

| Setup | Tokens per second | Gain of this step | Needed experts found on a card |
|---|---:|---:|---:|
| The engine as I ran it before | 44.6 | | 87.7% |
| + experts are never copied back to memory | 46.3 | +4% | 87.8% |
| + the engine's own rule, tuned: swaps four times as often, longer memory | 49.5 | +7% | 90.2% |
| **+ the learned forecast instead of that rule** | **53.3** | **+8%** | **92.5%** |

Together that is 19.5%. The forecast itself is worth about 8%: 9% on coding, 4% on prose and 10% on STEM. On one card it is
worth about 5%, again compared with the rule tuned for that card.

All speeds are measured in the real engine, not simulated: 24 prompts per start (coding, prose, STEM), 32K context,
about ±1% noise between starts. None of the prompts was in the training data, but I tested most designs on
the same 24, so they did influence my choices.

**What I learned**

- **Give the baseline a fair chance.** My first comparison credited the forecaster with 15%. Then I let the simple rule
  swap as often and tuned its memory, and about half of that was gone. 8% is what survived.
- **Cheap swaps mattered as much as good forecasts.** The first forecaster gained 4%. Most of the later gain came from
  making each swap cheaper and choosing without holding up the model.
- **Varied training data mattered more than the network.** In simulation, a forecaster trained on coding alone did
  worse on prose and STEM than the engine's simple policy. A network four times as wide, or attention over the past,
  added next to nothing.
- **The limit is information.** In simulation, telling the forecaster what the coming text is about closed at
  least 43% of the gap to a perfect forecast. Making it bigger closed about 1%.

[Results and methods](docs/RESULTS.md) has every experiment, including the ones that failed and the claims I had to
correct.

## Try it

You need Python 3.10 or newer. The simulator needs only NumPy: no GPU, no language model.

```bash
pip install -e .
python -m expert_forecast.simulate
```

It replays a [real recording](data/README.md) of three answers and counts the missing experts under each policy:

```
policy                            hit rate  missing per window  swaps per window
no swaps                             44.1%               506.9               0.0
recent use, every 4 windows          83.6%               177.7              17.8
recent use, every window             85.8%               159.1              19.5
recent use, longer memory            87.6%               138.3              36.4
learned forecast, every window       90.4%               108.7              36.3
perfect forecast, every window       91.7%                96.7              93.9
```

"Longer memory" is the tuned rule from the table above. The perfect forecast knows the future but keeps the same swap
limit, so it is not the best possible result. The simulator counts misses; it does not predict speed.

To train a small forecaster on an invented workload (about ten seconds on a laptop):

```bash
pip install -e ".[dev]"
python examples/train_on_synthetic.py
pytest
```

To train on your own model, record its expert use with the fork (`--dump-routing FILE --dump-hidden`), then:

```bash
python -m expert_forecast.recording FILE traces/one
python -m expert_forecast.train traces/one traces/two --profile expert-profile.bin --out runs/first
python -m expert_forecast.export runs/first/best.pt --profile expert-profile.bin --out forecaster.seccf2.bin
```

## What is where

| | |
|---|---|
| [`forecaster.py`](expert_forecast/forecaster.py), [`history.py`](expert_forecast/history.py) | The trained network and its inputs, in NumPy |
| [`controller.py`](expert_forecast/controller.py) | From forecast to swaps |
| [`cache.py`](expert_forecast/cache.py), [`simulate.py`](expert_forecast/simulate.py) | The cache simulator and the engine's own policy |
| [`net.py`](expert_forecast/net.py), [`data.py`](expert_forecast/data.py), [`train.py`](expert_forecast/train.py) | Training in PyTorch, with the whole data path on the GPU |
| [`recording.py`](expert_forecast/recording.py), [`export.py`](expert_forecast/export.py) | From engine recordings to training data, and from checkpoint to engine |

This is a cleaned-up version of the research code. I checked it against the original: the same swaps and the same
training steps, number for number, and forecasts equal to within rounding.

## Limits

- One language model, one machine (Xeon W-2135, 128 GB RAM, PCIe 3.0). Another model (even a different quantization)
  needs its own recordings and training. Another machine needs its own fine tuning of the transfer parameters.
- The gain depends on the hardware. With all experts on the GPU there is nothing to gain.
- I have not measured output quality. The forecaster does not touch the model's choices, but where an expert runs
  affects the last digits, [as in the unmodified engine](docs/HOW_IT_WORKS.md#does-it-change-the-output).
- Related work exists. [SeqMoE](https://arxiv.org/abs/2609.12978) (September 2026) also learns to forecast experts, up
  to 8 tokens ahead. I have not compared the two directly.

## Looped models: where I expect more

Looped models run the same layers several times for each token. I expect forecasting to gain more there, for two reasons:

- **More time for transfers.** Each token takes longer to compute, so more experts can be moved to the cards per token.
  A copy started during the first pass might even arrive in time for a later pass of the same token. Today, a copy for
  the very next step comes too late.
- **Each transfer can pay off more often.** An expert that is moved once can be used in every pass.

This is an expectation, not a result: I have not tested a looped model. It also depends on the passes using mostly the
same experts. If each pass picks different ones, the gain will be smaller.

## How it was made

I built this in December 2026, on a two-GPU server I assembled from used parts. The code was written with LLM coding
agents. I set the direction and made the design decisions: forecasting over several time ranges instead of prefetching
the next step, training on varied workloads, making swaps cheap, and which experiments to run, keep or drop.

The engine is [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT). Asynchronous swaps, the
recency policy and the arena for one GPU are their work.

[MIT license](LICENSE).
