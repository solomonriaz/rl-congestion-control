"""A single bottleneck link, simulated as a fluid queue, one monitor
interval (MI) at a time, for many links at once (vectorised over envs).

Each MI the sender sends at rate r (packets/s) for T seconds, T = the
current RTT. Packets first suffer random loss with probability p, then
join a FIFO queue drained at capacity C (packets/s), with room for B
packets; overflow is dropped. The queue changes linearly within the MI:

  q' = clip(q + (r (1 - p) - C) T, 0, B)

Delivered packets = what entered minus the change in queue minus overflow;
the MI's mean RTT = base RTT + mean queue / C. Capacity may change at MI
boundaries (time-varying links). Unresponsive cross traffic, when present,
takes a share x_t of capacity that follows a clipped AR(1) process around
its mean (lag-1 correlation 0.8, sd 0.15, between 0 and 0.9), so the
capacity left for the flow is noisy from one MI to the next; utilisation
is measured against that available capacity.

This is coarser than a packet-level simulator: queue dynamics within an
MI are linear, and window-based senders are modelled as sending
cwnd / RTT per MI. The baselines are checked against known behaviour in
the tests (Cubic's loss response, BBR's low queue and loss tolerance).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class LinkSpec:
    """Ranges to sample links from: (low, high) per parameter."""
    capacity_mbps: tuple = (1.2, 6.0)
    base_rtt_ms: tuple = (50.0, 500.0)
    buffer_bdp: tuple = (0.1, 4.0)  # buffer in multiples of the bandwidth-delay product
    loss: tuple = (0.0, 0.05)
    capacity_changes: float = 0.0  # mean capacity changes per 100 MIs (time-varying links)
    cross_traffic: float = 0.0  # mean share of capacity taken by other (unresponsive) traffic


PKT_BITS = 1500 * 8


class Links:
    def __init__(self, spec: LinkSpec, n, rng):
        self.n, self.rng, self.spec = n, rng, spec
        u = lambda lo_hi: rng.uniform(*lo_hi, n)  # noqa: E731
        self.cap0 = np.exp(rng.uniform(np.log(spec.capacity_mbps[0]), np.log(spec.capacity_mbps[1]), n)) * 1e6 / PKT_BITS
        self.cap = self.cap0.copy()
        self.base = u(spec.base_rtt_ms) / 1000
        self.buf = np.maximum(2.0, u(spec.buffer_bdp) * self.cap0 * self.base)
        self.loss = u(spec.loss)
        self.q = np.zeros(n)
        self.x = np.full(n, spec.cross_traffic)

    def rtt(self):
        # The flow's backlog drains at the capacity the cross traffic leaves it.
        return self.base + self.q / (self.cap * (1 - self.x))

    def step(self, rate):
        """Send at `rate` (packets/s) for one RTT. Returns a dict of per-MI stats."""
        if self.spec.capacity_changes > 0:
            change = self.rng.random(self.n) < self.spec.capacity_changes / 100
            factor = np.exp(self.rng.uniform(np.log(0.3), np.log(3.0), self.n))
            self.cap = np.where(change, np.clip(self.cap0 * factor, 0.2 * self.cap0, 4 * self.cap0), self.cap)
        if self.spec.cross_traffic > 0:
            noise = self.rng.normal(0, 0.15 * np.sqrt(1 - 0.8**2), self.n)
            self.x = np.clip(self.spec.cross_traffic + 0.8 * (self.x - self.spec.cross_traffic) + noise, 0.0, 0.9)
        avail = self.cap * (1 - self.x)
        T = self.rtt()
        sent = rate * T
        rand_lost = sent * self.loss
        inflow = sent - rand_lost
        q_unclipped = self.q + inflow - avail * T
        q_new = np.clip(q_unclipped, 0.0, self.buf)
        overflow = np.maximum(q_unclipped - self.buf, 0.0)
        delivered = inflow - (q_new - self.q) - overflow
        mean_q = (self.q + q_new) / 2
        self.q = q_new
        return {"T": T, "sent": sent, "delivered": delivered, "throughput": delivered / T,
                "rtt": self.base + mean_q / avail, "loss": (rand_lost + overflow) / np.maximum(sent, 1e-9),
                "overflow": overflow, "random_lost": rand_lost, "utilisation": delivered / (avail * T)}
