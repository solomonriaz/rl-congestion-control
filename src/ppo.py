"""PPO (Schulman et al., 2017) from scratch in PyTorch, for the vectorised
congestion-control environment. Gaussian policy with a learnt state-
independent log-std; separate value network; GAE(lambda); clipped
surrogate; observation normalisation with running statistics."""
import numpy as np
import torch
from torch import nn


class RunningNorm:
    def __init__(self, dim):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        b_mean, b_var, b = x.mean(0), x.var(0), len(x)
        delta = b_mean - self.mean
        tot = self.count + b
        self.mean = self.mean + delta * b / tot
        self.var = (self.var * self.count + b_var * b + delta**2 * self.count * b / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))


class Agent(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.pi, self.v = mlp(obs_dim, 1), mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.zeros(1))
        self.norm = RunningNorm(obs_dim)

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o).squeeze(-1), self.log_std.exp())

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            o = torch.from_numpy(self.norm(obs))
            if deterministic:
                return self.pi(o).squeeze(-1).numpy()
            d = self.dist(o)
            a = d.sample()
            return a.numpy(), d.log_prob(a).numpy(), self.v(o).squeeze(-1).numpy()


def train(make_env, steps, seed, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=4, minibatches=8, log=None):
    torch.manual_seed(seed)
    env = make_env(np.random.default_rng(seed))
    obs = env.reset()
    agent = Agent(obs.shape[1])
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    n, H = env.n, env.horizon
    done_steps = 0
    history = []
    while done_steps < steps:
        O, A, LP, V, R = [], [], [], [], []
        for _ in range(H):  # one full episode per rollout, all envs in lockstep
            agent.norm.update(obs)
            a, lp, v = agent.act(obs)
            O.append(agent.norm(obs))
            obs, r, done, _ = env.step(a)
            A.append(a)
            LP.append(lp)
            V.append(v)
            R.append(r)
        done_steps += n * H
        with torch.no_grad():
            last_v = agent.v(torch.from_numpy(agent.norm(obs))).squeeze(-1).numpy() * 0  # episode ends: no bootstrap
        R, V = np.array(R), np.array(V)
        adv = np.zeros_like(R)
        gae = 0
        for t in reversed(range(H)):
            nv = V[t + 1] if t + 1 < H else last_v
            delta = R[t] + gamma * nv - V[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        ret = adv + V
        O_t = torch.from_numpy(np.concatenate(O))
        A_t = torch.from_numpy(np.concatenate(A)).float()
        LP_t = torch.from_numpy(np.concatenate(LP)).float()
        ADV = torch.from_numpy(adv.reshape(-1)).float()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = torch.from_numpy(ret.reshape(-1)).float()
        idx = np.arange(len(O_t))
        for _ in range(epochs):
            np.random.default_rng(done_steps).shuffle(idx)
            for mb in np.array_split(idx, minibatches):
                d = agent.dist(O_t[mb])
                ratio = (d.log_prob(A_t[mb]) - LP_t[mb]).exp()
                pl = -torch.min(ratio * ADV[mb], ratio.clamp(1 - clip, 1 + clip) * ADV[mb]).mean()
                vl = ((agent.v(O_t[mb]).squeeze(-1) - RET[mb]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.001 * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
        history.append(float(R.mean()))
        if log:
            log(done_steps, history[-1])
        obs = env.reset()
    return agent, history
