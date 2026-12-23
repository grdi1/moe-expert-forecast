# Results and methods

Everything tested between 2 and 24 December 2026, including what failed. This page keeps the names used during the
project:

| Name | Meaning |
|---|---|
| M6 | The learned forecaster together with its swap controller, as opposed to the earlier ideas M1 to M5 |
| **S2v** | The final forecaster: [the model in this repository](../models/README.md) |
| S1, b4xA, b2g, ... | Earlier forecasters (section 6) |
| Choice ahead | Forecast and choice of swaps run beside the engine's main thread, so it does not wait |
| `STRATA_...`, `--adapt-...` | Settings of the engine. Most dropped experiments are not in the public fork |

## 1. In short

**The problem.** Qwen3.8-Flash-Next Q6_K_XL has 24,576 experts (48 layers × 512, about 102 GiB). Only about 32% fit on
the two GPUs together, 15% on the RTX 3090 alone. An expert that is needed but not on a GPU (a *miss*) slows decoding.
The project chooses better which experts to keep on the GPUs.

**Best setups** (all *measured*):

| Hardware and mode | Setup | tok/s | vs plain production | vs production + arena | Hit rate |
|---|---|---:|---:|---:|---:|
| Two cards, arena (context up to 262K) | S2v, card mode, choice ahead, a round every window, budget 96, R2 off | 53.36 | **+19.5%** | +14.9% | 92.7% |
| Two cards, no arena | S2v, card mode, rotation, a round every 2 windows, budget 96 or 192 | 50.9 | **+14.6%** | – | 91.3–92.0% |
| RTX 3090 only, arena | same as the first row | 44.96 | **+36.7%** | +11.0% | 76.4% |

All three were measured at 32K context, with 2 or 3 boots per setup.

**How much of it is the forecaster?** Production swaps every 4 windows and S2v every window, so part of the gain could come
from the rhythm alone. Two control runs on 2026-12-23 took the gain apart (two cards, arena, 3 boots per setup, 6 for S2v):

| Step | tok/s | Gain of the step |
|---|---:|---:|
| Production, no arena (measured on 12-22) | 44.64 | |
| + arena | 46.26 | +3.6% |
| + a round every window, usage counts tuned | 49.47 | +6.9% |
| + S2v instead of usage counts | 53.33 | **+7.8%** (+7.7% within one run) |

- **The fair number for the forecaster on two cards is about +8%**: coding +9.0%, prose +4.1%, STEM +9.6%, in the run that compared
  the two directly. Its slowest boot (53.09) is above the tuned policy's fastest (49.64).
- **How the policy was tuned.** I swept its memory and its swap threshold in the replay of one production recording, and measured
  the best setting the engine's options allow. The replay gave 176 misses per window for production, 148 with the memory kept as long as
  before, 141 tuned and 106 for S2v.
- **What is still open.** With changes to the engine (a lower entry threshold, or replacing any expert of the card) the
  simple policy would reach 132 to 136 misses per window in the replay. That was not built or measured.

**On one card it is about +5%.** The same steps on the RTX 3090 alone (control run on 2026-12-24, 3 boots per setup, 6 for S2v):

| Step | tok/s | Gain of the step |
|---|---:|---:|
| Production, no arena (measured on 12-23) | 32.88 | |
| + arena (measured on 12-23) | 40.50 | +23.2% |
| + a round every window, usage counts tuned | 42.49 | +4.9% |
| + S2v instead of usage counts | 44.84 | **+5.5%** (+5.3% within one run) |

- By workload, in the direct comparison: coding +4.0%, prose +4.3%, STEM +7.9%. S2v's slowest boot in that run (44.65) is above the
  tuned policy's fastest (42.60).
- **The policy was tuned again for one card.** The two-card setting (smallest gain 0.25) reached 42.05 tok/s. A smallest gain of
  0.75 misses slightly more but makes about a quarter fewer swaps, which all share one PCIe link here, and was 1.0% faster.
- Still larger smallest gains were not measured, and S2v's own settings were not tuned for one card either.

**What worked, in order of discovery**

1. Swapping experts without blocking decoding (`--adapt-async 1`): +15.1%.
2. Moving helper threads off the CPU core that decodes (`--aux-cpus auto`): about +20%.
3. A learned forecaster of expert use (M6), trained on varied routing traces: +4% (first model) to +7% (S1, S2v).
4. Making swaps cheap: exchange rotation, then the arena. Only then do larger rounds of swaps pay off.
5. Card mode: a new expert may replace one from any layer on the same card.
6. A round of swaps every window, chosen on a separate thread (choice ahead), so decoding never waits for it.

**What did not work**

- Prefetching experts for the very next window (M4, staging): the copies cost about as much as they save.
- Hand-written swap policies (M5): worse than production by 8 to 22% in simulation.
- Attention over the session's past windows (B3): no gain over plain usage history.
- Longer training or a wider network than S1: gains below 0.2 pp. Doubling and tripling the training data before S1
  also helped little.
- Weighting the near range (R2) more, in training or in the controller: no measurable gain online.

---

## 2. How to read the numbers

**Kinds of numbers.** They are not interchangeable:

| Kind | Meaning |
|---|---|
| *measured* | Tokens per second (or time per window) from real engine starts on the test machine |
| *estimated* | From a replay: a simulation of the expert cache on recorded traces. Gains are % of decode time saved against production. "Net" also subtracts the cost of the copies |
| *validation loss* | How well a forecaster predicts held-out data (lower is better). Says little about speed |

**Comparisons.** Percentages hold only against the baseline of the same test. Tests from different days used different
contexts, prompts and engine builds, so the gains in section 3 must not be added or multiplied. Boot-to-boot noise is
about ±1%; results from one boot are marked.

**"Production"** is the engine as I ran it every day before the forecaster. It swaps in the experts used most recently, up to
96 every 4 windows. Since 2026-12-05 it includes async swaps, `--aux-cpus auto` and MTP drafts, so later gains come on top.

**Terms**

| Term | Meaning |
|---|---|
| Window | One verify pass of the decoder: about 2.1 tokens, 40 to 50 ms on two cards |
| Hit rate | Share of expert uses served from a GPU |
| Round | One forecast, one choice of swaps and their copies |
| Budget | Largest number of swaps per round |
| R1, R2, R3, R4 | Forecast ranges: windows t+1; t+2 to t+4; t+5 to t+16; t+17 to t+64 |
| w, θ | Controller settings: weight of R4, and the smallest gain that justifies a swap |
| Layer mode, card mode | A new expert replaces one of the same layer, or any on the same card |
| Rotation | Evicted experts keep their RAM buffer instead of being moved within RAM |
| Arena | Every expert stays in RAM, so an evicted one is overwritten and never copied back |
| pp | Percentage points |

**Test sets for the replays:** D5 and D7 (my own coding sessions), dscode (coding), hwprose, hwstem, agswe
(agentic SWE-bench). "Mean of 4" is D5, dscode, hwprose, hwstem; "mean of 5" adds agswe.

---

## 3. All online results (measured)

Q6_K_XL on both cards unless stated. Each block has its own baseline.

| Date | Setup | Boots | tok/s | Gain | Hit rate |
|---|---|---:|---:|---:|---:|
| **12-02** | *Blocking swaps, write-back on* | 1 | 32.58 | baseline | 88.56% |
| | Write-back off | 1 | 33.94 | +4.2% | 88.27% |
| **12-02** | *Experts partly on SSD (48 GiB RAM budget)* | 1 | 26.85 | baseline | 88.06% |
| | Write-back off | 1 | 23.65 | −12% | 87.19% |
| **12-04** | *Blocking swaps* | 4 | 32.50 | baseline | 88.1–89.0% |
| | **Async swaps** (`--adapt-async 1`) | 2 | 37.41 | **+15.1%** | 86.8–88.2% |
| | Async, write-back off | 2 | 35.86 | +10.3% | ~87.6% |
| | Async, write-back off, 32 swaps per round | 1 | 37.62 | +15.7%, but prompts 18% slower | 83.8% |
| **12-05** | *Async production* | 3 | 34.95–36.32 | baseline | |
| | **`--aux-cpus auto`** | 3 | 43.0–43.9 | **about +20%** (−17.7% time per window) | |
| **12-06** | *Async + aux production* | 3 | 42.9 | baseline | 87.8–88.0% |
| | Swap copies in batches of 24 or 40 | 2 + 2 | 42.1 | about −2% | 86.2–86.7% |
| **12-11** | *Production* | 3 | 43.47 | baseline | |
| | b4xA (first M6 model online), budget 96 | 3 | 45.24 | **+4.05%** | +1.5 pp |
| **12-17** | *Production* | 3 | 43.18 | baseline | 86.93% |
| | S1, budget 96 | 3 | | +6.16% | 89.07% |
| | S2v, budget 96 | 3 | | **+6.95%** | 89.08% |
| | S1, budget 384 | 3 | | +5.44% | 89.77% |
| | S2v, budget 384 | 6 | | +6.96% | 89.8% |
| | S2v, budget 768 | 3 | | +5.00% | 89.73% |
| | S2v, budget 1,536 | 3 | | +3.16% | 89.24% |
| **12-18** | *Production* | 3 | 42.76 | baseline | 86.82% |
| | S2v, budget 96 | 3 | | +5.97% | +1.83 pp |
| | S2v, a round every 3 windows, budget 72 | 3 | | +6.21% | +1.64 pp |
| | S2v, budget 384 | 3 | | +6.83% | +2.77 pp |
| | S2v, card mode, budget 96 | 3 | | +7.83% | +1.96 pp |
| | S2v, budget 384, rotation | 3 | | **+10.84%** | +3.95 pp |
| **12-18** | *Production* | 3 | 42.74 | baseline | 86.83% |
| | Production + rotation | 3 | | +2.15% | +0.27 pp |
| | **S2v, card mode, budget 384, rotation** | 3 | | **+12.67%** | +4.30 pp |
| **12-18** | *Production, Q4_K_XL* | 3 | 62.42 | baseline | 92.67% |
| | S1D (reads the drafts), budget 96 | 3 | | **+5.04%** | +1.70 pp |
| | S1D + staging, 1 slot per layer | 3 | | +4.03% | +2.55 pp |
| | S1D + staging, 2 slots per layer | 3 | | +2.50% | +2.84 pp |
| **12-19** | *Production* | 3 | 43.41 | baseline | 87.02% |
| | S2v, card mode, budget 384 | 3 | 46.03 | +6.03% | 89.85% |
| | S2v, card mode, budget 384, rotation | 3 | 48.33 | **+11.34%** | 91.33% |
| **12-19, 32K** | *Production* | 3 | 44.96 | baseline | 87.84% |
| | Production + rotation | 3 | 45.55 | +1.31% | 87.69% |
| | Production + arena | 3 | 46.45 | +3.32% | 87.77% |
| | S2v, card mode, budget 384, rotation | 3 | 49.18 | +9.40% | 91.64% |
| | **S2v, card mode, budget 384, arena** | 3 | 50.82 | **+13.03%** | 91.80% |
| **12-21, 32K, arena** | *Production + arena* | 1 | 46.97 | baseline | 87.7% |
| | Inline choice, every 4 windows, budget 384 | 1 | 50.51 | +7.5% | 92.0% |
| | Inline choice, every window, budget 96 | 1 | 52.85 | **+12.5%** | 92.7% |
| | Inline choice, every window, budget 192 | 1 | 52.04 | +10.8% | 92.9% |
| | The same with an early forecast | 1 | 51.57 | no benefit | 93.1% |
| **12-22, 32K, arena** | *Inline, every window, budget 96* | 2 | 52.31 | baseline | 92.35% |
| | Faster inline | 2 | 53.23 | +1.76% | 92.56% |
| | **Choice ahead** | 2 | 53.73 | **+2.71%** | 92.38% |
| | Pipelined (b) | 2 | 52.10 | −0.40% | 92.28% |
| **12-22, 32K** | *Production* | 3 | 44.64 | baseline | 87.73% |
| | Production + arena | 3 | 46.44 | +4.0% | 88.04% |
| | **Choice ahead, budget 96, R2 off** | 3 | 53.36 | **+19.5%** | 92.74% |
| | Choice ahead, budget 96, R2 on | 3 | 53.65 | +20.2% | 92.70% |
| | Choice ahead, budget 192, R2 off | 3 | 53.16 | +19.1% | 93.09% |
| | Choice ahead, budget 192, R2 on | 3 | 52.85 | +18.4% | 93.29% |
| **12-22, 32K, no arena** | *Production* | 2 | 44.44 | baseline | 87.55% |
| | S2v, card mode, rotation, every 4 windows, budget 384 | 2 | 49.12 | +10.5% | 91.65% |
| | **The same every 2 windows, budget 192** | 2 | 50.93 | **+14.6%** | 91.95% |
| | The same every 2 windows, budget 96 | 2 | 50.92 | +14.6% | 91.31% |
| **12-23, 32K, no arena** | *Production* | 2 | 44.07 | baseline | 87.26% |
| | Every 4 windows, budget 384 | 2 | 48.99 | +11.2% | 91.71% |
| | Every 2 windows, budget 192 | 2 | 50.85 | +15.4% | 91.9% |
| | Overlapped rounds, every window, budget 96 | 3 | 50.62 | +14.9% | 92.2% |
| | Overlapped rounds, every window, budget 192 | 2 | 47.45 | +7.7% | 92.58% |
| **12-23, 32K, arena** | *Production + arena: recent use, every 4 windows* | 3 | 46.26 | baseline | 87.80% |
| | The same policy every window | 3 | 47.16 | +1.9% | 88.55% |
| | The same every window, memory kept as long as before (decay 0.915) | 3 | 48.68 | +5.2% | 89.87% |
| | **Choice ahead, budget 96** | 3 | 53.41 | **+15.5%** | 92.52% |
| **12-23, 32K, arena** | *Production + arena, tuned: every window, decay 0.97, smallest gain 0.25* | 3 | 49.47 | baseline | 90.20% |
| | **Choice ahead, budget 96** | 3 | 53.26 | **+7.7%** | 92.57% |
| **12-23, 32K, RTX 3090 only** | *Production* | 3 | 32.88 | baseline | 68.3% |
| | Production + arena | 3 | 40.50 | +23.2% | 68.3% |
| | **Choice ahead, budget 96** | 3 | 44.96 | **+36.7%** | 76.4% |
| | Choice ahead, budget 192 | 3 | 38.98 | +18.6% | 77.4% |
| **12-24, 32K, arena, RTX 3090 only** | *Production + arena, tuned: every window, decay 0.97, smallest gain 0.75* | 3 | 42.49 | baseline | 72.17% |
| | The same with smallest gain 0.25 | 3 | 42.05 | −1.0% | 72.29% |
| | **Choice ahead, budget 96** | 3 | 44.72 | **+5.3%** | 76.48% |

**Best setup by workload** (choice ahead, budget 96, R2 off):

| Workload | Two cards, vs production | Two cards, vs tuned production + arena | RTX 3090, vs production + arena | RTX 3090, vs tuned production + arena |
|---|---:|---:|---:|---:|
| Coding | +20.1% | +9.0% | +9.7% | +4.0% |
| Prose | +12.9% | +4.1% | +10.0% | +4.3% |
| STEM | +25.7% | +9.6% | +14.0% | +7.9% |

**The prompts.** All online tests since 2026-12-17 use the same 24 prompts: 8 coding, 8 prose, 8 STEM. None of them is in the
forecaster's training data, but they were used throughout development to choose between designs. The 12-11 test shared the prose
and STEM prompts and used eight other coding prompts; one of those lies at the edge of that model's training data.

---

## 4. Methods: engine and swap scheduling

How the experts are moved. Gains are *measured* unless marked.

| Method | What it does | Result | Verdict |
|---|---|---|---|
| Async swaps, `--adapt-async 1` | Swaps run beside decoding instead of stopping it every 4th window | +15.1%; the stall falls from 68.5 to 3.0 ms | **Used**, in production |
| `--aux-cpus auto` | Keeps helper threads off the decoding thread's CPU | about +20% | **Used**, in production |
| Write-back off | Evicted experts are not copied back to RAM | +4.2% with blocking swaps; worse than plain async; −12% with experts on SSD | Dropped |
| Smaller swap rounds (32) | Fewer swaps per round | Same speed, prompts 18% slower | Dropped |
| Copies in batches (24, 40) | Spreads a round's copies over several windows | About −2%: the hit rate falls 1.3 to 1.7 pp | Dropped |
| Copies from a helper thread | Issues copies from another thread | Saves about 15% of the copy cost, 60% was hoped for | Dropped |
| Rotation, `STRATA_EXCHANGE_ROTATE=1` | Swaps buffer ownership instead of moving experts within RAM | +1.3 to +2.2% for production; +5.0% for S2v with budget 384 | **Used** without the arena |
| Staging, `--secc-stage` | Spare GPU slots loaded with experts forecast for the next window | Break-even at best: 19 to 24% of the copies were used | Dropped |
| Arena on two cards | Every expert stays in RAM, nothing is copied back | +3.3 to +4.0% for production, +3.3% for S2v over rotation; +23.2% for production on one card | **Used** in the best setup |
| Inline choice, `STRATA_M6_PICK_INLINE=1` | The decoding thread waits for M6's choice, so swaps are ready one window earlier | Lands after 1 window instead of 2; costs about 0.85 ms per round | Replaced by choice ahead |
| Early forecast, `STRATA_M6_EARLY_FC=1` | Starts the forecast after the drafts | No benefit: nothing left to hide behind | Dropped |
| A round every window | Smaller rounds from a fresh forecast each window | +4.6% over a round every 4 windows (1 boot each) | **Used** in the arena |
| Production's policy every window | Usage counts, no forecaster | +1.9% as it is, +5.2% with its memory kept as long as before, +6.9% tuned | The fair baseline for S2v |
| Faster inline (fast selection, forecast right after the verify) | The same swaps chosen in 0.12 instead of 0.33 ms | +1.76% over inline | Selection **used**; the rest replaced by choice ahead |
| **Choice ahead**, `STRATA_M6_PICK_AHEAD=1` | The whole choice runs on its own thread while the next drafts are computed | +2.71% over inline; the wait falls from 0.81 to 0.02 ms | **Used** in the best setup |
| Pipelined (b), `STRATA_M6_PICK_AHEAD=2` | The same, started one window earlier, from older information | −0.40% tok/s, −2.30% time per window against inline | Dropped |
| Spare-slot pool (c) | Copies go to spare slots in the middle of a window | *Estimated* only: +0.28 pp over (b), below the +0.3 pp rule; −4.55 pp if such copies are expensive | Not built |
| A round every 2 windows, no arena | `--adapt-every 2` with rotation; settings only | +3.7% over a round every 4 windows | **Best without the arena** |
| Overlapped rounds, `STRATA_M6_OVERLAP=1` | Two rounds in flight without the arena | 50.62 against 50.85 tok/s for every 2 windows | Dropped |

**Limits found**

- **Arena context:** 262,144 is the largest safe context on the test machine (about 5.3 GiB of RAM left); 500,000 does not fit.
  This needs `kho=off`, which freed 13.3 GiB of RAM that could not be pinned.
- **One card, 192 swaps per window:** about 850 MB, longer than a window over one PCIe 3.0 link. The decoding thread most
  likely waits for them, which costs 9.8 ms per window.


---

## 5. Methods: early predictors, M1 to M5

The first idea was to *prefetch*: predict the next window's experts and copy them in time.

**Milestones**

| Milestone | What it was | Outcome |
|---|---|---|
| S0 | Async swaps against blocking swaps | Passed: +15.1% |
| M0 | Trace recorder and a faithful replay | Passed: hit rate within ±2 pp of the engine on every trace, worst 1.89 pp |
| M1 | Better usage counters | Dropped: history alone predicts too few of the misses |
| M2 | Prefetch from token pairs, offline | Passed offline (*estimated* +11.3 to +12.4%), before copy costs were known |
| M3 | The predictor running online without acting | Failed its overhead limit: 3.0% against 1% |
| M4 | Real prefetching into spare slots | Not built: *estimated* +1.2 to +1.7%, below the +3% gate |
| M5 | The hand-written policy choosing production's swaps | Not built: 8 to 22% worse than production (*estimated*) |
| M6 | A learned forecaster and a swap controller | The approach that worked (sections 6 and 7) |

**Methods**

| Method | What it does | Result | Kind | Verdict |
|---|---|---|---|---|
| Usage score `s` | Rates an expert by how often and how recently it was used | Precision 0.350 online, 0.511 after tuning six settings; badly calibrated | measured | Dropped |
| Isotonic calibration | Turns `s` into a true probability | Calibration error down to 0.019–0.038, but the ranking stays the same | offline | Dropped |
| Logistic regression, 6 features | Learns to combine the scores | +2.0 pp precision on average for experts not on the GPU | offline | Dropped: the features carry too little |
| Token-pair table (bigram) | Predicts experts from the previous and current token | Recall .23, precision .36 online | measured | Best early predictor |
| Shadow mode | Runs the predictor without acting on it | Costs 3.0% after a rewrite that halved its time | measured | Telemetry only |
| Prefetch, copies from the decoding thread | Bigram prefetch into spare slots | +1.2 to +1.7% | estimated | Not built |
| Prefetch, copies from a helper thread | The same with cheaper copies (assumed 9 µs) | +2.5 to +3.3%; up to +3.6% with a stricter threshold | estimated | Not built |
| M5, three variants | Rank swaps by the usage score, with eviction rules | −8.2 to −22.4% | estimated | Dropped: the score saturates and swapping freezes |
| Perfect replacement (Belady) | Ideal eviction with full knowledge of the future | About 5 pp higher hit rate than usage counts | estimated | Ceiling for eviction alone |


---

## 6. Methods: M6 forecasters

M6 forecasts how often each expert will be used in the four ranges, from its usage history and the model's own hidden
state. The replay numbers here count avoided misses only and use a simple controller: layer mode, budget 96, with w and θ
tuned per model for the first ones, and w 0.25, θ 0 for all models trained on varied data. Within a table the models can
be compared with each other. Today's controller gets more out of the same model.

**First models, trained on coding only** (*estimated*, % of decode time saved)

| Model | What is new | D5 | D7 | Verdict |
|---|---|---:|---:|---|
| B0 | Calibrated usage counts, not learned | +0.08 | +0.11 | Floor |
| B1 | Learned, usage history only | +3.46 | +3.49 | Replaced |
| B2 | + the model's hidden state and router scores | +4.28 | +5.51 | Replaced |
| B2 + MTP hidden state | Second hidden state from the draft head | same validation loss | | Dropped |
| **b2g** | B2 without router scores, trained on the GPU | +4.67 | +5.62 | Base for the next models |
| b2e | + averages of past hidden states | −0.87 | +1.93 | Dropped: memorises the training sessions |
| B3 (10 variants) | + attention over the last 128 to 8,192 windows | +4.67 | +5.32 | Dropped: no better than b2g at any length |

b2g failed on other workloads: −22.73% on prose and −11.93% on STEM. That led to training on varied data.

**Models trained on varied data** (*estimated*, % of decode time saved; online gains *measured*)

| Model | What is new | Mean of 4 | Mean of 5 | Online | Verdict |
|---|---|---:|---:|---:|---|
| b2gx | b2g on coding, prose and STEM (1.65M windows) | prose +2.42, STEM +4.26 | | | Varied data is what makes M6 general |
| b3x | The attention model on the same data | prose +2.50, STEM +4.49 | | | Dropped: ties b2gx, 1.6× the cost |
| b4x | + how well the context matches each expert, learned decay rates | +5.21 | | | Replaced |
| **b4xA** | + signals for a change of topic | +5.44 | +5.26 | +4.05% | First model in the engine |
| b4x + D | History adjusts the expert's description | +5.38 | | | Dropped: ties A |
| b4x + A + D | Both | +5.36 | | | Dropped |
| b4xA, R3 and R4 only | Trains only on the ranges the controller uses | +5.42 | | | Dropped: tie |
| b4xA_rmix | Ranges weighted ¼, ¼, 1, 1 | +5.53 | | | Weighting kept |
| b4xA + N4 | + 365,379 windows of agentic coding | +5.45 | | | Replaced |
| rmix + N4 | Both | +5.57 | +5.53 | | Replaced |
| Run A | 4.14M windows | +5.69 | +5.88 | | More data helps little |
| Run B | All 6.30M windows | +5.60 | | | Dropped |
| Run C | All data, sampled by session size | +5.67 | +5.94 | | Dropped: my own sessions lose |
| Run A + C (FiLM) | The context rescales the network | +5.90 | +6.07 | | Kept, part of S1 |
| Run A + E | Extra network per expert | +5.76 | +5.96 | | Dropped: loses on prose |
| Average of A + C and A + E | Two models together | | +6.31 | | Dropped: S1 is better alone |
| **S1** | FiLM, all data, slowly falling learning rate, balanced sampling | | +7.00 | +6.16% | Ties S2v |
| **S2v** | S1 trained twice as long, flatter sampling | | +7.11 | +6.95% | **Used** in every best setup |
| S1, averaged checkpoints | Average of late training states | same validation loss | | | Dropped |
| S1W | Shared layers 4× wider | | +7.17 | | Dropped: +0.17 pp for 3× the training time |
| S1D | + the drafted tokens for the next window | | +7.17 | +5.04% on Q4 | Sharpens only the next window |

The online gains of b4xA, S1 and S2v come from different days, each against its own production baseline.

**Retraining S2v for R2** (*estimated*, inline arena timing, card mode, budget 384, best R2 setting, mean of 5)

| R2 weight in training | R2 validation loss | Misses saved | Net |
|---|---:|---:|---:|
| 0.25 (S2v) | 0.1138 | +13.40% | +10.29% |
| 1 | 0.1130 | +13.60% | +10.42% |
| 2 | 0.1126 | +13.65% | +10.51% |
| 10 | 0.1123 | +13.62% | +10.31% |

The best one gains 0.22 pp, about the size of the noise. At weight 10 the other ranges get worse. Not exported.


---

## 7. Methods: M6 controller settings

| Setting tested | Replay (*estimated*) | Online (*measured*) | Verdict |
|---|---|---|---|
| Card mode instead of layer mode | +0.6 to +1.4 pp | +7.83% against +5.97% (budget 96) | **Used** |
| Retuned: w 0, θ 0.05, budget 384 | S1 +10.23% against +7.00% | No gain by itself; +10.84% with rotation | **Used**, once swaps are cheap |
| Budget 768 and 1,536 | – | +5.00% and +3.16%, below budget 384 | Dropped |
| Budget 192 instead of 96, a round every window | +1.3 to +1.5 pp of misses | −0.9% on two cards; far slower on one card | Dropped, budget 96 used |
| Ignoring R4 (w 0) with the first models | −0.5 to −0.9 pp | – | w 0.25 then; w 0 since the retune |
| Different settings per workload or region | At most +0.08 pp | – | Dropped |
| Acting on R2, old timing | +0.04 pp | – | Dropped |
| Acting on R2 in the arena | +0.9 to +1.5 pp of misses, about 0 after copies | 0.0% | Dropped |
| R1 to protect experts from eviction | 0 to +0.16 pp | – | No real effect |
| Small fast rounds (every 3 windows, budget 72) | More swaps per window, more gain | +6.21% against +5.97% | Dropped |
| Rounds every 4, 2 or 1 windows in the arena, inline choice, best net | +12.35, +13.23, +12.76 | Every window beats every 4 by 4.6% | Every window **used** |

**Replay against reality.** The replay predicts avoided misses well but not the cost of copies, so it ranks settings with
the same rhythm of rounds correctly and different rhythms wrongly. Only online tests decide those.

**Smaller hardware** (*estimated*, simulated before the real one-card test)

| Case | Model | Gain over production on the same hardware |
|---|---|---:|
| One 24 GB card, 2,700 slots | b2gx, card mode | D5 +4.16%, prose +4.75%, STEM +3.99% |
| One 12 GB card, 1,000 slots, 48 GB settings | S1, card mode | +3.54% tok/s |
| One 12 GB card, retuned (w 0, θ 0.15, budget 384) | S1, card mode | +4.84% tok/s |

---

## 8. Ceilings: what is still possible

What a perfect forecast would give, by replay (*estimated*, misses only unless marked). None of these can be deployed.

| Probe | Result | What it says |
|---|---|---|
| Perfect forecast of all ranges, simple controller | +19.62% (S1 +7.00%) | S1 reaches about a third of the ceiling |
| Perfect R3 only | +17.36% | R3 closes 82% of the gap under the old timing |
| Perfect R4 only | +16.78% | R4 closes 78% |
| S1 told the future's hidden state (S1F) | +12.44% | At least 43% of the gap is lost to not knowing the future text |
| Perfect R2, arena, a round every 4 windows | +26.58%, net +22.93% (S2v +13.30%, net +11.31%) | In the arena, R2 is where most of the remaining value is |
| Perfect R2, arena, a round every 2 windows | +31.05%, net +24.36% | The same |

Heavier training on R2 closed only about 2% of that gap, so the present inputs seem close to their limit. New information
is needed, for example drafts that follow the text actually sampled (coupled drafts).

---

## 9. Measured constants

| Quantity | Value |
|---|---|
| Cost of one miss | 0.134 ms (12-04 and 12-17); 0.107 ms, the value the replay uses (12-06); about 0.19 ms in the arena (12-22) |
| Cost of one swap, no arena | 22.6 µs up to 48 per window, 45.5 µs above; 91 µs for the 145th to 192nd copy |
| Cost of one swap, arena | 7.8 µs in one fit; a later fit found it small but could not pin it down |
| Size of one expert | 4.25 MiB; 101.7 GiB for all |
| PCIe 3.0 x16 | 12.3 GB/s per card |
| Experts on the GPUs at 32K, arena | 4,162 + 3,682 on two cards; 3,636 on the 3090 alone |
| Misses per window, two cards | 126 for production + arena, 81 for choice ahead |
| Misses per window, 3090 alone | 340 for production + arena, 265 for choice ahead |
| M6's cost on the decoding thread | 0.02 ms per round waiting, 0.045 ms to start the job |
| Noise between two training seeds | 0.08 to 0.25 pp per replay set, 0.0002 in validation loss |
| Training data | 6.30M windows |

---

## 10. Corrected claims

Earlier statements that turned out to be wrong. The tables above use the corrected values.

| Earlier claim | Correction |
|---|---|
| A perfect R2 is worth only +0.21 pp (12-18) | +13 to +15 pp of misses with arena timing. The first test used R2 only to choose victims, and with the old landing at t+3 |
| M5 is neutral, slightly positive (12-07) | 8 to 22% worse than production. Misses had been counted without the layer |
| Router scores add nothing (12-08) | Right, but the test behind it had run the wrong model. b2g confirmed it later |
| The usage score has 0.87–0.95 precision (12-03) | 0.16–0.32 for experts not on the GPU, the only ones worth predicting |
| Async swaps will give +39 to +41% (model, 12-04) | +15.1% measured |
| Shadow mode costs 1.7% (12-05) | About 7% with production's thread placement, 3.0% after the rewrite |
| Swapped-in experts are usable from window t+6 (replays before 12-18) | From t+3; from t+2 with the arena's inline choice |
| The replay's after-copies figure counts production's copies twice (12-16) | Withdrawn on 12-17: the online overhead matched what the replay charged |
| Large swap bursts are expensive in the arena (assumed, 12-19) | No burst penalty found on two cards. On one card, 192 swaps per window are too many |
| S2v gains +14.9% over production in the arena (12-22) | True, but about half of it is the rhythm of the swaps. Against the same policy tuned for a round every window it gains +7.7%. On one card, +11.0% became +5.3% in the same way |
| The spare-slot pool beats the pipelined design (first scoring, 12-21) | It was compared with a smaller production cache, which flattered it by about 1.1 pp |

---

## 11. Open and untested

| Question | State |
|---|---|
| 3090 alone: the usage policy with a smallest gain above 0.75 | Not measured; fewer swaps might make it slightly faster still |
| Choice ahead above 32K context | Works up to 230K tokens (one boot, 44–50 tok/s); not compared with production there |
| 3090 alone: budgets of 48 to 72, or not waiting for copies (`STRATA_ADAPT_ASYNC_WAIT=0`) | Not tested; the wait costs about 1.7 ms per window at budget 96 |
| Why the arena helps so much more on one card | Not measured |
| Coupled draft sampling (`--coupled-draft`) | In the engine, never measured here. Could raise draft acceptance and carry information about R2 |
| `--pipeline-windows 2` (first card starts the next window early) | Not tested; M6 switches itself off with it |
| Predicting experts a few layers ahead from the router | Not measured on this model |
| Staging fed by R2 | Not measured |
| S1D against S1 online, same model file | Not measured |
| Looped models, which run the same layers several times per token | Not tested. A larger gain is expected: more time per token for copies, and a copied expert can be used in every pass. It depends on how similar the experts of the passes are |
| Other models | The forecaster is trained on Qwen3.8-Flash-Next only; another model needs its own traces and training |
