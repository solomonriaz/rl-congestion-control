"""Cubic and BBR, per monitor interval (one RTT), vectorised over links.

Cubic (Ha, Rhee & Xu, 2008; RFC 8312): window grows as
W(t) = C (t - K)^3 + W_max, C = 0.4, K = cbrt(W_max (1 - beta) / C),
beta = 0.7, with t the time since the last loss; on a loss event the
window drops to beta x W. Slow start doubles the window each RTT until
the first loss. In the TCP-friendly region the window is at least what
standard TCP would reach (RFC 8312, section 4.2). A loss event happens in an MI if any packet was lost:
with random loss, probability 1 - (1 - p)^packets.

BBR v1 (Cardwell et al., 2016), simplified to per-RTT steps: bottleneck
bandwidth = max delivery rate over the last 10 RTTs; min RTT over 10 s;
pacing rate = gain x bandwidth with the ProbeBW gain cycle
[1.25, 0.75, 1, 1, 1, 1, 1, 1]; in-flight capped at 2 x BDP. Startup uses
gain 2.89 until bandwidth stops growing by 25% for 3 rounds, then one
drain round at 1/2.89. ProbeRTT: every 10 s, one round at 4 packets.
"""
import numpy as np


class Cubic:
    def __init__(self, links):
        n = links.n
        self.links = links
        self.w = np.full(n, 10.0)
        self.wmax = np.zeros(n)
        self.t_since = np.zeros(n)
        self.ss = np.ones(n, bool)

    def rate(self):
        return self.w / self.links.rtt()

    def update(self, st):
        rng = self.links.rng
        lossy_event = (st["overflow"] > 1e-9) | (rng.random(self.links.n) < 1 - (1 - self.links.loss) ** st["sent"])
        T = st["T"]
        self.t_since += T
        K = np.cbrt(self.wmax * (1 - 0.7) / 0.4)
        cubic_w = 0.4 * (self.t_since - K) ** 3 + self.wmax
        # TCP-friendly region (RFC 8312, 4.2): never slower than standard TCP would be.
        reno_w = self.wmax * 0.7 + 3 * (1 - 0.7) / (1 + 0.7) * self.t_since / T
        grow = np.where(self.ss, self.w * 2, np.maximum(np.maximum(cubic_w, reno_w), self.w))
        self.wmax = np.where(lossy_event, self.w, self.wmax)
        self.w = np.where(lossy_event, np.maximum(self.w * 0.7, 2.0), grow)
        self.t_since = np.where(lossy_event, 0.0, self.t_since)
        self.ss &= ~lossy_event


class BBR:
    GAINS = np.array([1.25, 0.75, 1, 1, 1, 1, 1, 1])

    def __init__(self, links):
        n = links.n
        self.links = links
        self.bw_hist = np.zeros((n, 10))
        self.min_rtt = np.full(n, np.inf)
        self.min_rtt_age = np.zeros(n)
        self.mode = np.zeros(n, int)  # 0 startup, 1 drain, 2 probe_bw, 3 probe_rtt
        self.full_bw = np.zeros(n)
        self.full_cnt = np.zeros(n, int)
        self.cycle = links.rng.integers(0, 8, n)
        self.init_rate = 10 / links.rtt()

    def bw(self):
        b = self.bw_hist.max(1)
        return np.where(b > 0, b, self.init_rate)

    def rate(self):
        bw = self.bw()
        gain = np.select([self.mode == 0, self.mode == 1, self.mode == 2], [2.89, 1 / 2.89, self.GAINS[self.cycle]], 1.0)
        pacing = gain * bw
        rtt_est = np.where(np.isfinite(self.min_rtt), self.min_rtt, self.links.rtt())
        cwnd = np.where(self.mode == 3, 4.0, 2 * bw * rtt_est)
        return np.minimum(pacing, cwnd / self.links.rtt())

    def update(self, st):
        self.bw_hist = np.roll(self.bw_hist, 1, axis=1)
        self.bw_hist[:, 0] = st["throughput"]
        self.min_rtt_age += st["T"]
        newmin = st["rtt"] < self.min_rtt
        self.min_rtt = np.where(newmin | (self.min_rtt_age > 10), st["rtt"], self.min_rtt)
        self.min_rtt_age = np.where(newmin | (self.min_rtt_age > 10), 0.0, self.min_rtt_age)
        bw = self.bw()
        # startup -> drain when bandwidth plateaus
        grew = bw > 1.25 * self.full_bw
        self.full_bw = np.where(grew, bw, self.full_bw)
        self.full_cnt = np.where(grew, 0, self.full_cnt + 1)
        to_drain = (self.mode == 0) & (self.full_cnt >= 3)
        to_probe = self.mode == 1
        leave_rtt = self.mode == 3
        self.cycle = np.where(self.mode == 2, (self.cycle + 1) % 8, self.cycle)
        self.mode = np.where(to_drain, 1, np.where(to_probe | leave_rtt, 2, self.mode))
        # ProbeRTT when the min-RTT sample is about to expire
        go_rtt = (self.mode == 2) & (self.min_rtt_age > 9.8)
        self.mode = np.where(go_rtt, 3, self.mode)
