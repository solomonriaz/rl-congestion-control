# Learnt congestion control vs Cubic and BBR, in and out of its training range

[![tests](https://github.com/solomonriaz/rl-congestion-control/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/rl-congestion-control/actions/workflows/tests.yml)

[Aurora](https://proceedings.mlr.press/v97/jay19a.html) (Jay et al., ICML 2019) trained a congestion controller with deep RL and reported beating TCP on links like those it was trained on. The question for anyone who would ship one: what happens on links it was *not* trained on?

This repo has four parts:

- a fluid bottleneck-link simulator;
- Cubic and BBR re-implemented, with Cubic checked against its RFC;
- an Aurora-style PPO agent trained from scratch;
- a scorecard on the training range and on five held-out conditions.

**Result.**

- **In its training range, PPO is the best controller.**
  - It runs links at 99.9% utilisation with queueing delay at 2.2% of the base RTT, against BBR's 95.3% and 2.6%.
  - Cubic manages 24.4%, because the training range includes 0–5% random loss.
- **Off its training range, it degrades, and no controller wins everywhere.** Capacity changes, which it never saw in training, cut its utilisation to 72.5% at 3 changes per 100 RTTs.
- **Training on noisy links buys robustness at a cost at home.** An agent trained with some capacity changes (half as frequent) and cross traffic recovers to 90.1% on that condition. But on ordinary links it keeps a 12× longer queue than the first agent (26.7% of base RTT vs 2.2%).
- **BBR loses under heavier random loss.** At 5–10% random loss, beyond the training range, BBR keeps 90.6% utilisation. Both PPO agents fall to about 79% on average, and on a tenth of links to under 47%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="The learned controller wins at home and slips on links it never saw. training range 99.9% PPO (learned), 95.3% BBR, 24.4% Cubic; capacity changes 72.5% PPO (learned), 88.2% BBR, 28.5% Cubic">
</picture>

## Method

**Link** ([`src/link.py`](src/link.py)). One bottleneck, simulated as a fluid queue one monitor interval (MI, one RTT) at a time, for hundreds of links at once.

- Packets first suffer random loss, then join a FIFO with a finite buffer. Overflow is dropped.
- RTT = base RTT + queue / capacity.
- Links are drawn from ranges:

| | training range |
|---|---|
| capacity | 1.2–6 Mbps, log-uniform |
| base RTT | 50–500 ms |
| buffer | 0.1–4 × the bandwidth-delay product |
| random loss | 0–5% |

- Optional effects:
  - capacity that jumps (×0.3–×3) at random MIs;
  - unresponsive cross traffic taking an AR(1)-varying share of capacity.

**Baselines** ([`src/baselines.py`](src/baselines.py)).

- **Cubic**, per [RFC 8312](https://www.rfc-editor.org/rfc/rfc8312): C = 0.4, β = 0.7, slow start, the TCP-friendly region, multiplicative decrease on any loss in an MI.
- **BBR v1**, simplified to per-RTT steps:
  - bandwidth = max delivery rate over 10 RTTs;
  - min RTT over 10 s;
  - ProbeBW gain cycle [1.25, 0.75, 1, …];
  - in-flight capped at 2 × BDP;
  - Startup, Drain and ProbeRTT phases.

**Agent** ([`src/env.py`](src/env.py), [`src/ppo.py`](src/ppo.py)). As in Aurora:

- **Observation:** a history of 10 MIs of (latency gradient, latency ratio, sending ratio).
- **Action:** a multiplicative rate change, r ← r(1 + 0.025a), or r/(1 − 0.025a) for a < 0.
- **Reward:** this repo's choice, unitless so every link counts the same:

      utilisation − 0.2 × (RTT / base RTT − 1) − 10 × loss rate

  A full link is worth 1. Doubling the RTT with queueing costs 0.2; 1% loss costs 0.1.
- **Training:** PPO written from scratch, with
  - a Gaussian policy;
  - GAE (λ = 0.95);
  - clip 0.2;
  - 64 links in parallel;
  - 4M steps per agent;
  - 3 seeds.

Two agents:

- **PPO**: trained on the training range above.
- **PPO, trained on noisy links**: the same range, plus 1.5 capacity changes per 100 MIs and cross traffic averaging 15% of capacity.

**Evaluation.** Every controller runs on the same 500 fresh links per condition for 400 MIs. The first 100 MIs are discarded as start-up. The agents act deterministically, using the policy mean, and results are averaged over the 3 training seeds.

**Check of Cubic** (in the tests):

- Over a grid of RTT (50, 200 ms) and loss rate (0.1%, 1%), the simulated Cubic window is 1.01–1.21× the RFC 8312 response function; the test accepts 0.8–1.35×. At 0.01% loss, outside the tested grid, the gap reaches 1.26×.
- Without random loss, Cubic fills the buffer (bufferbloat).
- BBR keeps a low queue and tolerates 5% random loss.

## Results

From `metrics.json`. "Queue" is the mean queueing delay as a share of base RTT; reward as defined above. Over the 3 seeds, the PPO numbers vary with s.d. ≤ 0.05 in utilisation, except under 5–10% loss (see `seed_sd` in `metrics.json`).

| condition | Cubic: util / queue | BBR: util / queue | PPO: util / queue | PPO, noisy-trained: util / queue | reward: Cubic | reward: BBR | reward: PPO | reward: PPO, noisy |
|---|---|---|---|---|---|---|---|---|
| training range | 24.4% / 2.9% | 95.3% / 2.6% | **99.9% / 2.2%** | 100% / 26.7% | −0.03 | 0.68 | **0.73** | 0.67 |
| training range, no random loss | 99.9% / 171.6% | 97.7% / 3.0% | **100% / 3.0%** | 100% / 36.7% | 0.65 | 0.97 | **0.99** | 0.90 |
| held out: buffer 0.02–0.1 BDP | 24.1% / 0.1% | 93.8% / 0.9% | **99.9% / 2.4%** | 100% / 7.4% | −0.02 | 0.53 | **0.72** | 0.27 |
| held out: 3 capacity changes / 100 RTTs | 28.5% / 8.1% | 88.2% / 61.7% | 72.5% / 22.0% | **90.1% / 35.5%** | 0.00 | 0.23 | 0.28 | **0.44** |
| held out: 10 capacity changes / 100 RTTs | 28.6% / 6.4% | 87.5% / 124.4% | 56.0% / 24.0% | **75.7% / 40.6%** | 0.01 | −0.36 | 0.13 | **0.25** |
| held out: cross traffic, mean 30% | 34.2% / 6.6% | 99.1% / 208.0% | 73.1% / 5.5% | **91.3% / 21.3%** | 0.06 | −0.58 | 0.45 | **0.59** |
| held out: random loss 5–10% | 10.3% / 0.0% | **90.6% / 1.9%** | 78.7% / 0.6% | 78.8% / 6.2% | −0.66 | **0.14** | 0.02 | 0.01 |

**Reading the table.**

- **Random loss is what sinks Cubic in the training range, by design.**
  - Cubic reads any loss as congestion. Its window then follows the RFC's response function, about 5–12 packets at 1–5% loss.
  - Without random loss, Cubic fills the link and the buffer, with queueing at 1.7× the base RTT.
  - This is the regime Aurora and PCC were built for, so the training range favours learnt and model-based controllers.
- **PPO beats BBR where it was trained, and in shallow buffers.**
  - It holds a queue of about 2% of the RTT and full utilisation.
  - BBR's probing gain (1.25×) causes small periodic queues, plus losses when the buffer is shallow: 4.4% loss vs 2.6% configured.
- **Dynamics outside training hurt PPO's utilisation.**
  - When capacity jumps or cross traffic fluctuates, the agent backs off and recovers slowly.
  - BBR's 10-RTT max filter instead overestimates the bandwidth available. It keeps utilisation high but builds large queues, with 13–22% loss. Its reward goes negative under frequent changes and cross traffic.
  - Neither is what an operator wants.
- **Noisy training helps on those conditions and costs elsewhere.** The noisy-trained agent has the best reward under capacity changes and cross traffic. But it learnt to keep a standing queue as a buffer against drops in capacity:
  - 26.7% of base RTT on ordinary links, 12× the first agent's;
  - 7.1% loss in shallow buffers.
- **Heavy random loss beyond the training range breaks both agents.** On some links they misread loss as congestion and cut their rate:
  - 10th-percentile utilisation is 47% (PPO) and 19% (noisy-trained), against 88% for BBR;
  - the seed-to-seed s.d. of the first agent's utilisation is 0.19 there.
- **Scale.** A separate run on 20–200 Mbps links with 5–30 ms RTTs gives the agents the same numbers as the training range. The observations and the fluid model are scale-free, so that run is a consistency check, not evidence of generalisation.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 5 tests, ~1 s
python experiment.py      # ~5 min on an M4 (CPU); writes metrics.json
```

## Limitations

- **The simulator is a fluid model.** It has no packet-level effects (ACK clocking, burstiness, delayed ACKs), and queue dynamics are linear within an MI. Results on real links or in ns-3/Pantheon can differ, especially for Cubic and BBR.
- **The baselines are not the kernel implementations.** Cubic matches its RFC's response function, but HyStart, pacing and SACK details are absent. BBR is a per-RTT simplification of v1, not v2 or v3. Its large queues under cross traffic partly reflect v1's known aggressiveness and partly this simplification.
- **One flow per link.** There is no fairness or friendliness experiment, against itself or against Cubic. For deployment, that matters as much as anything here.
- **The reward weights are a choice.** Different weights change which controller "wins" on reward. Utilisation, queue and loss are reported separately for that reason.

## Data

No data are downloaded. All links are simulated from seeds.

## License

MIT
