"""Aurora-style congestion-control environment (Jay et al., ICML 2019),
vectorised over many links.

Every monitor interval (one RTT) the agent sees, for each of its last 10
MIs: the latency gradient (change in mean RTT over the MI, divided by MI
length), the latency ratio (MI mean RTT / lowest RTT seen so far) and
the sending ratio (packets sent / packets delivered). It picks a in R;
the rate becomes r (1 + 0.025 a) if a >= 0, else r / (1 - 0.025 a).

Reward per MI (unitless, so links of different speeds weigh the same):
  utilisation - 2 x (mean RTT / base RTT - 1) x 0.1 - 10 x loss rate
i.e. a full link is worth 1; doubling the RTT with queueing costs 0.2;
1% loss costs 0.1. Aurora's own reward uses absolute units
(10 x throughput - 1000 x latency - 2000 x loss); this normalised
version is a design choice of this repo, stated as such.
"""
import numpy as np

from .link import Links

HIST = 10
STEP = 0.025


def reward(st, links):
    return st["utilisation"] - 0.2 * (st["rtt"] / links.base - 1) - 10 * st["loss"]


class CCEnv:
    def __init__(self, spec, n, rng, horizon=400):
        self.spec, self.n, self.rng, self.horizon = spec, n, rng, horizon

    def reset(self):
        self.links = Links(self.spec, self.n, self.rng)
        # Start somewhere between 0.3x and 1.5x of capacity, unknown to the agent.
        self.rate = self.links.cap * np.exp(self.rng.uniform(np.log(0.3), np.log(1.5), self.n))
        self.hist = np.zeros((self.n, HIST, 3))
        self.hist[:, :, 1] = 1.0
        self.hist[:, :, 2] = 1.0
        self.min_rtt = np.full(self.n, np.inf)
        self.prev_rtt = self.links.rtt()
        self.t = 0
        return self.obs()

    def obs(self):
        return self.hist.reshape(self.n, -1).astype(np.float32)

    def step(self, action):
        a = np.clip(action, -10, 10)
        self.rate = np.where(a >= 0, self.rate * (1 + STEP * a), self.rate / (1 - STEP * a))
        self.rate = np.clip(self.rate, 0.05 * self.links.cap0, 20 * self.links.cap0)
        st = self.links.step(self.rate)
        self.min_rtt = np.minimum(self.min_rtt, st["rtt"])
        feats = np.stack([(st["rtt"] - self.prev_rtt) / st["T"], st["rtt"] / self.min_rtt,
                          np.clip(st["sent"] / np.maximum(st["delivered"], 1e-6), 0, 10)], -1)
        self.prev_rtt = st["rtt"]
        self.hist = np.concatenate([self.hist[:, 1:], feats[:, None]], 1)
        self.t += 1
        return self.obs(), reward(st, self.links), self.t >= self.horizon, st


class RateController:
    """Wraps a trained policy (deterministic: the Gaussian's mean) so it can be
    evaluated like the baselines."""

    def __init__(self, policy):
        self.policy = policy
