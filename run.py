"""Frozen evaluation harness & parallel experiment runner for Flappy Bird RL.

Usage:
  python run.py --mode smoke   # ~1s sanity check (check_env + 50-ep smoke)
  python run.py --mode pilot   # ~30s 3-seed check across all 11 configs
  python run.py --mode full    # ~2.5m 10-seed locked benchmark + endurance + saved models
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
import numpy as np
from gymnasium.utils.env_checker import check_env

from env import FlappyBirdEnv
from agents import TabularAgent, TileCodingAgent

# Immutable evaluation protocol (matches proposal & Stage 2 report exactly)
EVAL_SEED_START = 10_000
EVAL_EPISODES = 20
ENDURANCE_SEED_START = 20_000
ENDURANCE_EPISODES = 20
ENDURANCE_MAX_STEPS = 15_000  # ~299 pipes max (breaks the 59-pipe cap)
PROBE_SEED_START = 30_000
PROBE_EPISODES = 5
PROBE_EVERY = 250

# The 3-Act experiment ladder (each config changes one clear factor)
# Tabular configs train for 5,000 eps (matching Stage 2); Tile-coded configs reach mastery in 2,000 eps.
EXPERIMENTS = [
    # Act I: Reproducing & diagnosing failure modes (5,000 eps)
    {"id": "tab_sparse_3d",      "label": "Tabular Q (Sparse, 3D)",       "act": 1, "kind": "tabular", "algo": "q_learning",   "reward": "sparse", "state": "basic",    "alpha": 0.1, "lam": 0.0,  "ties": "first",  "eps": 5000},
    {"id": "tab_shaped_3d",      "label": "Tabular Q (Naive Shaped, 3D)", "act": 1, "kind": "tabular", "algo": "q_learning",   "reward": "shaped", "state": "basic",    "alpha": 0.1, "lam": 0.0,  "ties": "first",  "eps": 5000},
    {"id": "tab_pbrs_3d",        "label": "Tabular Q (PBRS, 3D)",         "act": 1, "kind": "tabular", "algo": "q_learning",   "reward": "pbrs",   "state": "basic",    "alpha": 0.1, "lam": 0.0,  "ties": "first",  "eps": 5000},
    {"id": "tab_random_ties_3d", "label": "Tabular Q (Random Ties, 3D)",  "act": 1, "kind": "tabular", "algo": "q_learning",   "reward": "sparse", "state": "basic",    "alpha": 0.1, "lam": 0.0,  "ties": "random", "eps": 5000},
    {"id": "tab_sparse_4d",      "label": "Tabular Q (Expanded 4D)",      "act": 1, "kind": "tabular", "algo": "q_learning",   "reward": "sparse", "state": "expanded", "alpha": 0.1, "lam": 0.0,  "ties": "first",  "eps": 5000},
    {"id": "tab_qlam_3d",        "label": "Tabular Q(λ=0.85) (3D)",       "act": 1, "kind": "tabular", "algo": "q_lambda",     "reward": "sparse", "state": "basic",    "alpha": 0.1, "lam": 0.85, "ties": "first",  "eps": 5000},
    # Act II: Generalization × Credit Assignment (2×2 factorial, 2,000 eps)
    {"id": "tile_sarsa0_3d",     "label": "Tile SARSA(λ=0) (Basic 3D)",   "act": 2, "kind": "tile",    "algo": "sarsa_lambda", "reward": "sparse", "state": "basic",    "alpha": 0.4, "lam": 0.0,  "ties": "first",  "eps": 2000},
    {"id": "tile_sarsa0_4d",     "label": "Tile SARSA(λ=0) (Expanded 4D)","act": 2, "kind": "tile",    "algo": "sarsa_lambda", "reward": "sparse", "state": "expanded", "alpha": 0.4, "lam": 0.0,  "ties": "first",  "eps": 2000},
    {"id": "tile_sarsa_3d",      "label": "Tile SARSA(λ=0.85) (Basic 3D)","act": 2, "kind": "tile",    "algo": "sarsa_lambda", "reward": "sparse", "state": "basic",    "alpha": 0.4, "lam": 0.85, "ties": "first",  "eps": 2000},
    {"id": "tile_sarsa_4d",      "label": "Tile SARSA(λ=0.85) (4D)",      "act": 2, "kind": "tile",    "algo": "sarsa_lambda", "reward": "sparse", "state": "expanded", "alpha": 0.4, "lam": 0.85, "ties": "first",  "eps": 2000},
    # Act III: On-policy safety vs off-policy optimality (2,000 eps)
    {"id": "tile_qlam_4d",       "label": "Tile Q(λ=0.85) (Expanded 4D)", "act": 3, "kind": "tile",    "algo": "q_lambda",     "reward": "sparse", "state": "expanded", "alpha": 0.4, "lam": 0.85, "ties": "first",  "eps": 2000},
]


def heuristic_policy(obs):
    """Simple physics rule: flap when 15 px below gap center."""
    return int(obs[0] > obs[3] + 15)


def evaluate_policy(policy_fn, episodes=EVAL_EPISODES, seed_start=EVAL_SEED_START, max_steps=3000):
    """Evaluate a greedy policy on fixed unseen levels; return score, survival, cap rate, and safety margin."""
    env = FlappyBirdEnv(reward_mode="sparse", max_steps=max_steps, track_clearance=True)
    scores, lengths, caps, clearances = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_start + ep)
        ep_steps = 0
        while True:
            obs, _, term, trunc, info = env.step(policy_fn(obs))
            ep_steps += 1
            if info["inside_pipe"] and not term:
                clearances.append(info["clearance"])
            if term or trunc:
                scores.append(info["score"])
                lengths.append(ep_steps)
                caps.append(int(trunc and not term))
                break
    return {
        "mean_pipes": float(np.mean(scores)),
        "per_level": [int(s) for s in scores],
        "mean_steps": float(np.mean(lengths)),
        "cap_rate": float(np.mean(caps)),
        "mean_clearance_px": float(np.mean(clearances)) if clearances else 0.0,
    }


def make_agent(cfg, seed):
    if cfg["kind"] == "tabular":
        return TabularAgent(
            state_rep=cfg["state"], algo=cfg["algo"], alpha=cfg["alpha"],
            gamma=0.99, lam=cfg["lam"], eps_start=0.1, tie_breaking=cfg["ties"], seed=seed,
        )
    return TileCodingAgent(
        state_rep=cfg["state"], algo=cfg["algo"], num_tilings=8, alpha=cfg["alpha"],
        gamma=0.99, lam=cfg["lam"], eps_start=0.1, tie_breaking=cfg["ties"], seed=seed,
    )


def run_single(args):
    cfg, seed, eps_override, eval_eps, run_endurance, save_models, model_dir = args
    episodes = int(eps_override if eps_override is not None else cfg["eps"])
    t0 = time.perf_counter()
    env = FlappyBirdEnv(reward_mode=cfg["reward"], max_steps=3000, gamma=0.99)
    agent = make_agent(cfg, seed)

    train_scores, train_steps = [], []
    probe_eps, probe_scores = [], []
    eval_rng = np.random.default_rng(seed + 999_999)
    probe_every = 100 if episodes <= 2000 else PROBE_EVERY

    for ep in range(episodes):
        sc, st = agent.train_episode(env, ep=ep, total_eps=episodes, seed=seed * 100_000 + ep)
        train_scores.append(sc)
        train_steps.append(st)

        # Save evolution snapshots for seed 0 of flagship Tile SARSA(λ) 4D & 3D
        if save_models and seed == 0 and cfg["id"] in {"tile_sarsa_4d", "tile_sarsa_3d"} and (ep + 1) in {10, 200}:
            os.makedirs(model_dir, exist_ok=True)
            agent.save(os.path.join(model_dir, f"{cfg['id']}_seed0_ep{ep + 1}.pkl"))

        if episodes >= probe_every and (ep + 1) % probe_every == 0:
            pr = evaluate_policy(
                lambda o: agent.act(o, eps=0.0, rng=eval_rng),
                episodes=PROBE_EPISODES, seed_start=PROBE_SEED_START, max_steps=3000,
            )
            probe_eps.append(ep + 1)
            probe_scores.append(pr["mean_pipes"])

    std_eval = evaluate_policy(
        lambda o: agent.act(o, eps=0.0, rng=eval_rng),
        episodes=eval_eps, seed_start=EVAL_SEED_START, max_steps=3000,
    )
    endurance_eval = None
    if run_endurance:
        endurance_eval = evaluate_policy(
            lambda o: agent.act(o, eps=0.0, rng=eval_rng),
            episodes=ENDURANCE_EPISODES, seed_start=ENDURANCE_SEED_START, max_steps=ENDURANCE_MAX_STEPS,
        )

    if save_models and seed == 0:
        os.makedirs(model_dir, exist_ok=True)
        agent.save(os.path.join(model_dir, f"{cfg['id']}_seed0.pkl"))

    arr = np.asarray(train_scores, dtype=np.float64)
    w = min(100, len(arr))
    ma = np.convolve(arr, np.ones(w) / w, mode="valid")[::10].tolist() if len(arr) >= w else arr.tolist()

    return {
        "id": cfg["id"],
        "label": cfg["label"],
        "act": cfg["act"],
        "seed": int(seed),
        "episodes": episodes,
        "eval": std_eval,
        "endurance": endurance_eval,
        "probe_eps": probe_eps,
        "probe_scores": probe_scores,
        "train_ma100_step10": [round(v, 3) for v in ma],
        "last500_train_mean": float(np.mean(train_scores[-500:])),
        "mean_train_steps": float(np.mean(train_steps)),
        "nonzero_entries": agent.num_states(),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Flappy Bird RL — Physics Beats Hacks")
    p.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    p.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="models")
    args = p.parse_args()

    for rm in ("sparse", "shaped", "pbrs"):
        check_env(FlappyBirdEnv(reward_mode=rm), skip_render_check=True)
    print("check_env passed for sparse, shaped, and pbrs.", flush=True)

    if args.mode == "smoke":
        eps_override, seeds, eval_eps, run_endurance, save_models = 50, [0], 5, False, False
    elif args.mode == "pilot":
        eps_override, seeds, eval_eps, run_endurance, save_models = None, [0, 1, 2], 20, True, False
    else:
        eps_override, seeds, eval_eps, run_endurance, save_models = None, list(range(10)), 20, True, True

    rng0 = np.random.default_rng(0)
    baselines = {
        "random": evaluate_policy(lambda o: int(rng0.integers(2)), episodes=eval_eps),
        "heuristic": evaluate_policy(heuristic_policy, episodes=eval_eps),
        "heuristic_endurance": evaluate_policy(
            heuristic_policy, episodes=ENDURANCE_EPISODES,
            seed_start=ENDURANCE_SEED_START, max_steps=ENDURANCE_MAX_STEPS,
        ) if run_endurance else None,
    }
    print(f"Random: {baselines['random']['mean_pipes']:.2f} | Heuristic: {baselines['heuristic']['mean_pipes']:.2f} pipes", flush=True)

    # Sort longest jobs first so multiprocessing finishes with minimal tail latency
    jobs = [(cfg, s, eps_override, eval_eps, run_endurance, save_models, args.models)
            for cfg in reversed(EXPERIMENTS) for s in seeds]
    t0 = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with Pool(processes=min(args.workers, len(jobs))) as pool:
            runs = pool.map(run_single, jobs)
    else:
        runs = [run_single(j) for j in jobs]
    wall = time.perf_counter() - t0

    os.makedirs(args.out, exist_ok=True)
    payload = {
        "mode": args.mode,
        "seeds": seeds,
        "wall_sec": round(wall, 2),
        "baselines": baselines,
        "configs": EXPERIMENTS,
        "runs": runs,
    }
    out_path = os.path.join(args.out, f"runs_{args.mode}.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nCompleted {len(runs)} runs in {wall:.1f}s -> {out_path}\n", flush=True)
    for cfg in EXPERIMENTS:
        rs = [r for r in runs if r["id"] == cfg["id"]]
        m = np.mean([r["eval"]["mean_pipes"] for r in rs])
        cap = 100 * np.mean([r["eval"]["cap_rate"] for r in rs])
        clr = np.mean([r["eval"]["mean_clearance_px"] for r in rs])
        end_str = f" | endur={np.mean([r['endurance']['mean_pipes'] for r in rs]):6.1f}" if run_endurance else ""
        print(f"  {cfg['label']:32s} ({cfg['eps']:4d}ep)  pipes={m:5.2f}  cap={cap:4.0f}%  margin={clr:4.1f}px{end_str}", flush=True)


if __name__ == "__main__":
    main()
