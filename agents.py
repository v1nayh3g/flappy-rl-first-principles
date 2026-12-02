"""Clean, fast RL agents for Flappy Bird (Tabular & Tile-Coded).

All algorithms live side-by-side so the math is transparent:
  1. TabularAgent:    Q-learning, SARSA, Watkins's Q(λ), and SARSA(λ)
  2. TileCodingAgent: Linear SARSA(λ) and Q(λ) over overlapping shifted grids
"""

from collections import defaultdict
import pickle
import numpy as np


def discretize(obs, state_rep="basic"):
    """Hard-bin discretization matching the proposal & Stage 2 experiments."""
    bird_y, vel, dx, gap_y, gap_after = obs
    s = (int(dx // 10), int(np.clip(bird_y - gap_y, -150, 150) // 10), int(vel))
    if state_rep == "expanded":
        s += (int(np.clip(gap_after - gap_y, -200, 200) // 25),)
    return s


def greedy_action(q0, q1, rng=None, tie_breaking="first"):
    """Select greedy action; tie_breaking='first' matches NumPy argmax (action 0 = coast)."""
    if q1 > q0:
        return 1
    if q0 > q1 or tie_breaking == "first":
        return 0
    return int(rng.integers(2))


class TabularAgent:
    """Tabular TD control supporting 1-step and replacing eligibility traces (λ)."""

    def __init__(
        self,
        state_rep="basic",
        algo="q_learning",
        alpha=0.1,
        gamma=0.99,
        lam=0.0,
        eps_start=0.1,
        q_init=0.0,
        tie_breaking="first",
        seed=0,
    ):
        self.state_rep = state_rep
        self.algo = algo
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.eps_start = float(eps_start)
        self.q_init = float(q_init)
        self.tie_breaking = tie_breaking
        self.rng = np.random.default_rng(seed)
        self.q = defaultdict(self._init_entry)

    def _init_entry(self):
        return np.full(2, self.q_init, dtype=np.float64)

    def q_values(self, obs):
        s = discretize(obs, self.state_rep)
        return self.q[s] if s in self.q else np.full(2, self.q_init, dtype=np.float64)

    def act(self, obs, eps=0.0, rng=None):
        r = self.rng if rng is None else rng
        if eps > 0.0 and r.random() < eps:
            return int(r.integers(2))
        q = self.q_values(obs)
        return greedy_action(q[0], q[1], r, self.tie_breaking)

    def epsilon(self, ep, total_eps):
        return self.eps_start * max(0.0, 1.0 - ep / max(1.0, total_eps / 2.0))

    def train_episode(self, env, ep, total_eps, seed):
        eps = self.epsilon(ep, total_eps)
        obs, _ = env.reset(seed=seed)
        s = discretize(obs, self.state_rep)

        # Fast exact 1-step Q-learning path (preserves exact RNG call order of pilot/Stage 2)
        if self.algo == "q_learning" and self.lam == 0.0:
            steps = 0
            while True:
                qs = self.q[s]
                a = int(self.rng.integers(2)) if self.rng.random() < eps else greedy_action(qs[0], qs[1], self.rng, self.tie_breaking)
                obs2, r, term, trunc, info = env.step(a)
                s2 = discretize(obs2, self.state_rep)
                steps += 1
                target = r if term else r + self.gamma * self.q[s2].max()
                qs[a] += self.alpha * (target - qs[a])
                s = s2
                if term or trunc:
                    return info["score"], steps

        # General path: SARSA, SARSA(λ), and canonical Watkins's Q(λ)
        on_policy = self.algo in {"sarsa", "sarsa_lambda"}
        decay = self.gamma * self.lam
        traces = {}
        qs = self.q[s]
        a = int(self.rng.integers(2)) if self.rng.random() < eps else greedy_action(qs[0], qs[1], self.rng, self.tie_breaking)

        steps = 0
        while True:
            obs2, r, term, trunc, info = env.step(a)
            s2 = discretize(obs2, self.state_rep)
            steps += 1
            qs2 = self.q[s2]
            a2 = int(self.rng.integers(2)) if self.rng.random() < eps else greedy_action(qs2[0], qs2[1], self.rng, self.tie_breaking)

            if term:
                target = r
            elif on_policy:
                target = r + self.gamma * qs2[a2]
            else:
                target = r + self.gamma * (qs2[0] if qs2[0] >= qs2[1] else qs2[1])

            delta = target - self.q[s][a]

            if self.lam == 0.0:
                self.q[s][a] += self.alpha * delta
            else:
                traces[(s, a)] = 1.0  # replacing trace
                step_scale = self.alpha * delta
                for (st, ac), tr in traces.items():
                    self.q[st][ac] += step_scale * tr

                is_exploratory = (not on_policy) and (not term) and (qs2[a2] < max(qs2[0], qs2[1]))
                if is_exploratory:
                    traces.clear()
                else:
                    traces = {k: v * decay for k, v in traces.items() if v * decay >= 1e-3}

            s, a = s2, a2
            if term or trunc:
                return info["score"], steps

    def num_states(self):
        return len(self.q)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"kind": "tabular", "state_rep": self.state_rep, "q_init": self.q_init,
                         "tie_breaking": self.tie_breaking, "q": dict(self.q)}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        ag = cls(state_rep=d["state_rep"], q_init=d["q_init"], tie_breaking=d["tie_breaking"])
        ag.q.update(d["q"])
        return ag


class TileCodingAgent:
    """Linear SARSA(λ) or Q(λ) with pure-Python/NumPy asymmetric overlapping tile coding.

    Zero hash collisions: each of `num_tilings` grids maps clipped continuous features
    onto coarse bins shifted by odd-integer offsets (Sutton & Barto, Ch. 9.5.4).
    """

    def __init__(
        self,
        state_rep="basic",
        algo="sarsa_lambda",
        num_tilings=8,
        alpha=0.4,
        gamma=0.99,
        lam=0.85,
        eps_start=0.1,
        tie_breaking="first",
        seed=0,
    ):
        self.state_rep = state_rep
        self.algo = algo
        self.num_tilings = int(num_tilings)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.eps_start = float(eps_start)
        self.tie_breaking = tie_breaking
        self.rng = np.random.default_rng(seed)
        self.expanded = state_rep == "expanded"

        # Bounds & bins per tiling (effective resolution = span / (bins * num_tilings))
        if not self.expanded:
            bins, offsets = (6, 10, 6), (1, 3, 5)
            self._dims = (7, 11, 7)
            self._strides = (77, 7, 1)
        else:
            bins, offsets = (6, 10, 6, 6), (1, 3, 5, 7)
            self._dims = (7, 11, 7, 7)
            self._strides = (539, 49, 7, 1)

        tpt = 1
        for d in self._dims:
            tpt *= d
        self.n_tiles = self.num_tilings * tpt
        self._bases = tuple(t * tpt for t in range(self.num_tilings))
        self._shifts = tuple(
            tuple((t * off) / self.num_tilings for off in offsets)
            for t in range(self.num_tilings)
        )
        # Precomputed scales: dx in [-12, 150], dy in [-150, 150], v in [-9, 10], dgap in [-200, 200]
        self._s0 = bins[0] / 162.0
        self._s1 = bins[1] / 300.0
        self._s2 = bins[2] / 19.0
        self._s3 = (bins[3] / 400.0) if self.expanded else 0.0

        # Flat Python list of floats for fast scalar indexing in the trace update loop
        self.w = [0.0] * (2 * self.n_tiles)

    def _tile_indices(self, obs):
        bird_y = float(obs[0])
        vel = float(obs[1])
        dx = float(obs[2])
        gap_y = float(obs[3])

        x0 = -12.0 if dx < -12.0 else (150.0 if dx > 150.0 else dx)
        dy = bird_y - gap_y
        x1 = -150.0 if dy < -150.0 else (150.0 if dy > 150.0 else dy)
        x2 = -9.0 if vel < -9.0 else (10.0 if vel > 10.0 else vel)

        u0 = (x0 + 12.0) * self._s0
        u1 = (x1 + 150.0) * self._s1
        u2 = (x2 + 9.0) * self._s2

        bases = self._bases
        shifts = self._shifts
        if not self.expanded:
            st0, st1 = 77, 7
            return [
                bases[t]
                + (6 if (c0 := int(u0 + sh[0])) > 6 else c0) * st0
                + (10 if (c1 := int(u1 + sh[1])) > 10 else c1) * st1
                + (6 if (c2 := int(u2 + sh[2])) > 6 else c2)
                for t, sh in enumerate(shifts)
            ]

        dg = float(obs[4]) - gap_y
        x3 = -200.0 if dg < -200.0 else (200.0 if dg > 200.0 else dg)
        u3 = (x3 + 200.0) * self._s3
        st0, st1, st2 = 539, 49, 7
        return [
            bases[t]
            + (6 if (c0 := int(u0 + sh[0])) > 6 else c0) * st0
            + (10 if (c1 := int(u1 + sh[1])) > 10 else c1) * st1
            + (6 if (c2 := int(u2 + sh[2])) > 6 else c2) * st2
            + (6 if (c3 := int(u3 + sh[3])) > 6 else c3)
            for t, sh in enumerate(shifts)
        ]

    def _q_pair(self, tiles):
        w = self.w
        off = self.n_tiles
        q0 = 0.0
        q1 = 0.0
        for idx in tiles:
            q0 += w[idx]
            q1 += w[idx + off]
        return q0, q1

    def q_values(self, obs):
        q0, q1 = self._q_pair(self._tile_indices(obs))
        return np.array([q0, q1], dtype=np.float64)

    def act(self, obs, eps=0.0, rng=None):
        r = self.rng if rng is None else rng
        if eps > 0.0 and r.random() < eps:
            return int(r.integers(2))
        q0, q1 = self._q_pair(self._tile_indices(obs))
        return greedy_action(q0, q1, r, self.tie_breaking)

    def epsilon(self, ep, total_eps):
        return self.eps_start * max(0.0, 1.0 - ep / max(1.0, total_eps / 2.0))

    def train_episode(self, env, ep, total_eps, seed):
        eps = self.epsilon(ep, total_eps)
        obs, _ = env.reset(seed=seed)
        tiles = self._tile_indices(obs)
        q0, q1 = self._q_pair(tiles)
        a = int(self.rng.integers(2)) if self.rng.random() < eps else greedy_action(q0, q1, self.rng, self.tie_breaking)

        on_policy = self.algo == "sarsa_lambda"
        step_size = self.alpha / self.num_tilings
        decay = self.gamma * self.lam
        n_tiles = self.n_tiles
        w = self.w
        traces = {}

        steps = 0
        while True:
            obs2, r, term, trunc, info = env.step(a)
            steps += 1
            tiles2 = self._tile_indices(obs2)
            nq0, nq1 = self._q_pair(tiles2)
            a2 = int(self.rng.integers(2)) if self.rng.random() < eps else greedy_action(nq0, nq1, self.rng, self.tie_breaking)

            if term:
                target = r
            elif on_policy:
                target = r + self.gamma * (nq1 if a2 == 1 else nq0)
            else:
                target = r + self.gamma * (nq1 if nq1 > nq0 else nq0)

            delta = target - (q1 if a == 1 else q0)
            act_off = n_tiles if a == 1 else 0
            for idx in tiles:
                traces[idx + act_off] = 1.0  # replacing trace

            scale = step_size * delta
            for tidx, tr in traces.items():
                w[tidx] += scale * tr

            if (not on_policy) and (not term) and ((nq1 if a2 == 1 else nq0) < (nq1 if nq1 > nq0 else nq0)):
                traces.clear()
            elif decay > 0.0:
                traces = {k: nv for k, v in traces.items() if (nv := v * decay) >= 1e-2}
            else:
                traces.clear()

            tiles, q0, q1, a = tiles2, nq0, nq1, a2
            if term or trunc:
                return info["score"], steps

    def num_states(self):
        return sum(1 for v in self.w if v != 0.0)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "kind": "tile", "state_rep": self.state_rep, "algo": self.algo,
                "num_tilings": self.num_tilings, "tie_breaking": self.tie_breaking,
                "w": np.asarray(self.w, dtype=np.float64),
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        ag = cls(state_rep=d["state_rep"], algo=d["algo"],
                 num_tilings=d["num_tilings"], tie_breaking=d["tie_breaking"])
        ag.w = d["w"].tolist()
        return ag
