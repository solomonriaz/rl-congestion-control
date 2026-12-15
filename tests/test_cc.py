import numpy as np

from src.baselines import BBR, Cubic
from src.env import CCEnv
from src.evaluate import run_baseline
from src.link import LinkSpec, Links


def rfc8312_window(rtt, p):
    """Average Cubic window (RFC 8312, 5.1), or Reno's 1.22 / sqrt(p) if larger."""
    cubic = (0.4 * 3.7 / (4 * 0.3)) ** 0.25 * rtt**0.75 / p**0.75
    return max(cubic, 1.22 / np.sqrt(p))


def test_fluid_link_conserves_packets():
    links = Links(LinkSpec(), 50, np.random.default_rng(0))
    q0 = links.q.copy()
    st = links.step(links.cap * 1.7)
    lhs = st["sent"]
    rhs = st["delivered"] + st["random_lost"] + st["overflow"] + (links.q - q0)
    assert np.allclose(lhs, rhs)
    assert np.all(links.q <= links.buf + 1e-9) and np.all(st["utilisation"] <= 1 + 1e-9)


def test_cubic_matches_rfc8312_response_function():
    for rtt in (0.05, 0.2):
        for p in (1e-3, 1e-2):
            spec = LinkSpec(capacity_mbps=(1000, 1000), base_rtt_ms=(rtt * 1000,) * 2, loss=(p, p), buffer_bdp=(1, 1))
            links = Links(spec, 200, np.random.default_rng(0))
            c = Cubic(links)
            w = []
            for i in range(1500):
                st = links.step(c.rate())
                if i > 200:
                    w.append(st["sent"])
                c.update(st)
            assert 0.8 < np.mean(w) / rfc8312_window(rtt, p) < 1.35


def test_cubic_fills_buffer_without_random_loss():
    r = run_baseline(Cubic, LinkSpec(loss=(0, 0), buffer_bdp=(1, 1)), 200, 0)
    assert r["utilisation"] > 0.95 and r["queue_delay_over_base_rtt"] > 0.5  # bufferbloat


def test_bbr_low_queue_and_loss_tolerant():
    r = run_baseline(BBR, LinkSpec(loss=(0, 0), buffer_bdp=(1, 1)), 200, 0)
    assert r["utilisation"] > 0.9 and r["queue_delay_over_base_rtt"] < 0.1
    lossy = run_baseline(BBR, LinkSpec(loss=(0.05, 0.05)), 200, 0)
    assert lossy["utilisation"] > 0.85


def test_env_action_semantics():
    env = CCEnv(LinkSpec(loss=(0, 0)), 4, np.random.default_rng(0))
    env.reset()
    r0 = env.rate.copy()
    env.step(np.array([4.0, -4.0, 0.0, 0.0]))
    assert np.allclose(env.rate[:2], [r0[0] * 1.1, r0[1] / 1.1]) and np.allclose(env.rate[2:], r0[2:])
    assert env.obs().shape == (4, 30)
