"""Aurora-style RL congestion control vs Cubic and BBR, in a fluid simulator.

    python experiment.py     # writes metrics.json; ~15 min on an M4

PPO agents are trained with 3 seeds on randomised links (the training
range), and, as an ablation, 3 more on the same range with some
time-varying capacity and cross traffic mixed in ("noisy links").
Every controller is then scored on fresh links from the training range
and on held-out conditions. Every number in the README comes
from metrics.json.
"""
import json
import pathlib

import numpy as np
import torch

from src.baselines import BBR, Cubic
from src.env import CCEnv
from src.evaluate import run_agent, run_baseline
from src.link import LinkSpec
from src.ppo import train

ROOT = pathlib.Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
STEPS = 4_000_000
N_ENVS = 64
N_EVAL, EVAL_SEED = 500, 12345
TRAIN = LinkSpec()
TRAIN_NOISY = LinkSpec(capacity_changes=1.5, cross_traffic=0.15)
EVAL = {
    "training range": TRAIN,
    "training range, no random loss": LinkSpec(loss=(0.0, 0.0)),
    "held out: capacity changes (3 per 100 RTTs)": LinkSpec(capacity_changes=3.0),
    "held out: capacity changes (10 per 100 RTTs)": LinkSpec(capacity_changes=10.0),
    "held out: cross traffic, mean 30% of capacity": LinkSpec(cross_traffic=0.3),
    "held out: random loss 5-10%": LinkSpec(loss=(0.05, 0.10)),
    "held out: buffer 0.02-0.1 BDP": LinkSpec(buffer_bdp=(0.02, 0.1)),
    "scale check: 20-200 Mbps, 5-30 ms": LinkSpec(capacity_mbps=(20.0, 200.0), base_rtt_ms=(5.0, 30.0)),
}


def main():
    torch.set_num_threads(4)
    agents, curves = {}, {}
    for label, spec in (("PPO", TRAIN), ("PPO, trained on noisy links", TRAIN_NOISY)):
        for s in SEEDS:
            agent, hist = train(lambda rng, spec=spec: CCEnv(spec, N_ENVS, rng), STEPS, s)
            agents[(label, s)] = agent
            curves[f"{label}, seed {s}"] = hist
            print(label, s, "final train reward", round(hist[-1], 3), flush=True)
    results = {}
    for cond, spec in EVAL.items():
        results[cond] = {"Cubic": run_baseline(Cubic, spec, N_EVAL, EVAL_SEED),
                         "BBR": run_baseline(BBR, spec, N_EVAL, EVAL_SEED)}
        for label in ("PPO", "PPO, trained on noisy links"):
            per_seed = [run_agent(agents[(label, s)], spec, N_EVAL, EVAL_SEED) for s in SEEDS]
            results[cond][label] = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
            results[cond][label]["seed_sd"] = {k: float(np.std([r[k] for r in per_seed])) for k in ("utilisation", "reward",
                                                                                                    "queue_delay_over_base_rtt")}
        print(cond, {k: (round(v["utilisation"], 3), round(v["queue_delay_over_base_rtt"], 3), round(v["reward"], 3))
                     for k, v in results[cond].items()}, flush=True)
    out = {"setup": {"train_steps": STEPS, "envs": N_ENVS, "seeds": SEEDS, "eval_links": N_EVAL,
                     "train_spec": TRAIN.__dict__, "train_noisy_spec": TRAIN_NOISY.__dict__,
                     "eval_specs": {k: v.__dict__ for k, v in EVAL.items()}},
           "results": results, "training_curves": curves}
    (ROOT / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
