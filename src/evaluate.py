"""Run any controller on a set of links and summarise per-link outcomes."""
import numpy as np

from .baselines import BBR, Cubic
from .env import CCEnv, reward
from .link import Links


def run_baseline(cls, spec, n, seed, steps=400, warmup=100):
    links = Links(spec, n, np.random.default_rng(seed))
    ctl = cls(links)
    stats = []
    for _ in range(steps):
        st = links.step(ctl.rate())
        ctl.update(st)
        stats.append((st, reward(st, links)))
    return summarise(stats[warmup:], links)


def run_agent(agent, spec, n, seed, steps=400, warmup=100):
    env = CCEnv(spec, n, np.random.default_rng(seed), horizon=steps)
    obs = env.reset()
    stats = []
    for _ in range(steps):
        obs, r, _, st = env.step(agent.act(obs, deterministic=True))
        stats.append((st, r))
    return summarise(stats[warmup:], env.links)


def summarise(stats, links):
    util = np.mean([s["utilisation"] for s, _ in stats], 0)
    qdelay = np.mean([(s["rtt"] - links.base) / links.base for s, _ in stats], 0)
    p95 = np.percentile([s["rtt"] / links.base for s, _ in stats], 95, axis=0)
    sent = np.sum([s["sent"] for s, _ in stats], 0)
    lost = np.sum([s["sent"] * s["loss"] for s, _ in stats], 0)
    rew = np.mean([r for _, r in stats], 0)
    return {"utilisation": float(util.mean()), "utilisation_p10": float(np.percentile(util, 10)),
            "queue_delay_over_base_rtt": float(qdelay.mean()), "rtt_p95_over_base": float(np.mean(p95)),
            "loss": float(np.mean(lost / sent)), "random_loss_configured": float(links.loss.mean()),
            "reward": float(rew.mean())}
