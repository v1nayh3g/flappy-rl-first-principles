"""Publication-quality, human-connecting visualizations & HUD hero GIF.

Generates all visuals strictly from results/runs_<mode>.json and models/*.pkl:
  1. figures/fig1_physics_trap.{pdf,png}      — First-principles flap & steep-drop traps
  2. figures/fig2_ladder.{pdf,png}            — 3-Act result ladder (Cap 59 + Cap 299 endurance)
  3. figures/fig3_brain_maps.{pdf,png}        — Learned (dy, v) policy heatmaps + learning speed
  4. figures/fig4_evolution_safety.{pdf,png}  — Ep 10 -> 500 -> 5k ghost trail + safety margin
  5. figures/hero_demo.gif                    — Animated gameplay with live Q-advantage HUD
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

from env import FlappyBirdEnv, GAP, BIRD_R, SAFE_HALF, PIPE_W, PIPE_SPEED, PIPE_SPACING, FLAP_VEL, GRAVITY, MAX_VEL
from agents import TabularAgent, TileCodingAgent
from run import heuristic_policy, EVAL_SEED_START

# Clean modern publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfd",
    "axes.edgecolor": "#cbd5e1",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "axes.labelcolor": "#0f172a",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

COLORS = {
    "tab_qlam_3d": "#991b1b",
    "tab_sparse_4d": "#dc2626",
    "tab_shaped_3d": "#ef4444",
    "tab_random_ties_3d": "#f97316",
    "tab_pbrs_3d": "#f59e0b",
    "tab_sparse_3d": "#2563eb",
    "tile_sarsa0_3d": "#0891b2",
    "tile_sarsa0_4d": "#0d9488",
    "tile_qlam_4d": "#a855f7",
    "tile_sarsa_4d": "#7c3aed",
    "tile_sarsa_3d": "#10b981",
}


def save_both(fig, stem, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def sim_flap(y0, frames=18):
    y, v = float(y0), float(FLAP_VEL)
    xs, ys = [0.0], [y]
    for f in range(1, frames + 1):
        y += v
        xs.append(f * PIPE_SPEED)
        ys.append(y)
        v = min(v + GRAVITY, MAX_VEL)
    return np.array(xs), np.array(ys)


def sim_coast(y0, v0=0.0, frames=25):
    y, v = float(y0), float(v0)
    xs, ys = [0.0], [y]
    for f in range(1, frames + 1):
        v = min(v + GRAVITY, MAX_VEL)
        y += v
        xs.append(f * PIPE_SPEED)
        ys.append(y)
    return np.array(xs), np.array(ys)


def fig1_physics_trap(out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Flap trap inside a pipe
    ax1.add_patch(Rectangle((0, -85), PIPE_W, 35, facecolor="#16a34a", edgecolor="#14532d", alpha=0.88))
    ax1.add_patch(Rectangle((0, 50), PIPE_W, 35, facecolor="#16a34a", edgecolor="#14532d", alpha=0.88))
    ax1.axhspan(7, SAFE_HALF, color="#22c55e", alpha=0.14, label="Safe flap sweet spot (+7 to +38 px)")
    ax1.axhspan(-SAFE_HALF, 7, color="#ef4444", alpha=0.09, label="Fatal flap zone (−38 to +7 px)")
    ax1.axhline(-SAFE_HALF, color="#dc2626", ls="--", lw=1.1)
    ax1.axhline(0, color="#64748b", ls=":", lw=1.0)
    ax1.axhline(7, color="#15803d", ls="--", lw=1.1)

    # Naive shaping reward curve on right side
    dys = np.linspace(-80, 80, 200)
    r_shape = 0.1 * np.maximum(0.0, 1.0 - np.abs(dys) / GAP)
    ax1.fill_betweenx(dys, 78, 78 - r_shape * 180, color="#f59e0b", alpha=0.25)
    ax1.plot(78 - r_shape * 180, dys, color="#d97706", lw=1.8, label="Naive shaped bonus (peaks at Δy=0)")

    # Fatal flap at dy=0 vs safe flap at dy=+18
    x0, y0 = sim_flap(0.0, 15)
    ax1.plot(10 + x0, y0, color="#dc2626", lw=2.3, label="Flap at Δy=0 → hits ceiling (f=6)")
    ax1.scatter([10, 10 + x0[6]], [0, y0[6]], color=["#facc15", "#dc2626"], s=[60, 70], marker="o", zorder=5, edgecolor="#0f172a")
    ax1.annotate("Crash (−39px < −38px)", xy=(10 + x0[6], y0[6]), xytext=(34, -58),
                 fontsize=8, color="#b91c1c", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1))

    x1, y1 = sim_flap(18.0, 15)
    ax1.plot(10 + x1, y1, color="#15803d", lw=2.3, label="Flap at Δy=+18 → safe apex (−27px)")
    ax1.scatter([10, 10 + x1[9]], [18, y1[9]], color=["#facc15", "#15803d"], s=[60, 45], zorder=5, edgecolor="#0f172a")

    ax1.set_xlim(-6, 80)
    ax1.set_ylim(78, -78)  # invert y so up is up!
    ax1.set_xlabel("Horizontal travel inside pipe (px)")
    ax1.set_ylabel("Bird height relative to gap center Δy (px)")
    ax1.set_title("(a) The 45 px Flap Trap vs. Naive Reward Shaping")
    ax1.legend(fontsize=7.3, loc="lower left", framealpha=0.92)

    # Panel B: Steep drop lookahead
    g1, g2 = 100.0, 285.0
    p1x, p2x = 15.0, 15.0 + PIPE_SPACING
    for px, g in ((p1x, g1), (p2x, g2)):
        ax2.add_patch(Rectangle((px, 0), PIPE_W, g - GAP / 2, facecolor="#16a34a", edgecolor="#14532d", alpha=0.88))
        ax2.add_patch(Rectangle((px, g + GAP / 2), PIPE_W, 400 - (g + GAP / 2), facecolor="#16a34a", edgecolor="#14532d", alpha=0.88))
        ax2.axhspan(g - SAFE_HALF, g + SAFE_HALF, xmin=(px - 5) / 245, xmax=(px + PIPE_W + 5) / 245, color="#22c55e", alpha=0.12)

    exit_x = p1x + PIPE_W
    xc, yc = sim_coast(g1, v0=0.0, frames=25)
    xf, yf = sim_flap(g1, frames=25)
    ax2.plot(exit_x + xc, yc, color="#15803d", lw=2.4, label="Coast at exit → clears Pipe 2")
    ax2.plot(exit_x + xf, yf, color="#dc2626", lw=2.4, ls="--", label="Flap at exit → slams Pipe 2 top")
    ax2.scatter([exit_x], [g1], color="#facc15", s=65, zorder=5, edgecolor="#0f172a")
    ax2.annotate("82 px too high!", xy=(exit_x + xf[-1], yf[-1]), xytext=(92, 118),
                 fontsize=8.2, color="#b91c1c", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1))

    ax2.set_xlim(5, 240)
    ax2.set_ylim(390, 10)
    ax2.set_xlabel("Horizontal position x (px)")
    ax2.set_ylabel("Screen height y (px)")
    ax2.set_title("(b) Steep-Drop Physics: Why 4D Lookahead Matters")
    ax2.legend(fontsize=7.6, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig1_physics_trap", out_dir)


def fig2_ladder(data, out_dir):
    runs = data["runs"]
    configs = data["configs"]
    has_end = all(r.get("endurance") is not None for r in runs)

    # Sort cleanly by Act then mean score ascending (so top of chart = mastery!)
    order = [
        "tab_qlam_3d", "tab_sparse_4d", "tab_shaped_3d", "tab_random_ties_3d", "tab_pbrs_3d",
        "tab_sparse_3d", "tile_sarsa0_3d", "tile_sarsa0_4d", "tile_qlam_4d", "tile_sarsa_4d", "tile_sarsa_3d",
    ]
    cfg_map = {c["id"]: c for c in configs}
    order = [cid for cid in order if cid in cfg_map]

    ncols = 2 if has_end else 1
    fig, axes = plt.subplots(1, ncols, figsize=(11.2 if has_end else 6.8, 5.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    y_pos = np.arange(len(order))
    labels = [cfg_map[cid]["label"] for cid in order]

    for panel_idx, (ax, key, title, cap_val, h_val) in enumerate([
        (axes[0], "eval", "(a) Standard Unseen Benchmark (20 Levels, Cap = 59)", 59, data["baselines"]["heuristic"]["mean_pipes"]),
        (axes[1] if has_end else None, "endurance", "(b) Endurance Stress Test (20 Levels, Cap = 299)", 299,
         data["baselines"]["heuristic_endurance"]["mean_pipes"] if has_end and data["baselines"].get("heuristic_endurance") else None),
    ][:ncols]):
        ax.axvline(cap_val, color="#94a3b8", ls=":", lw=1.2, label=f"Episode cap ({cap_val})")
        if h_val is not None:
            ax.axvline(h_val, color="#475569", ls="--", lw=1.2, label=f"Heuristic ({h_val:.1f})")

        for idx, cid in enumerate(order):
            vals = np.array([r[key]["mean_pipes"] for r in runs if r["id"] == cid], dtype=np.float64)
            col = COLORS.get(cid, "#2563eb")
            m = float(np.mean(vals))
            se = float(stats.sem(vals)) if len(vals) > 1 else 0.0
            ci = se * float(stats.t.ppf(0.975, len(vals) - 1)) if len(vals) > 1 and se > 0 else 0.0

            # Individual seed jittered dots
            jitter = np.linspace(-0.18, 0.18, len(vals))
            ax.scatter(vals, idx + jitter, color=col, alpha=0.45, s=22, zorder=3)
            # Mean + 95% CI bar
            ax.errorbar(m, idx, xerr=ci, fmt="D", color=col, markersize=6.5, elinewidth=2.0, capsize=3.5, zorder=4)
            # Direct value label
            offset = 1.6 if cap_val == 59 else 7.0
            ax.text(min(m + ci + offset, cap_val + offset * 0.2), idx, f"{m:.1f}", va="center", fontsize=8, fontweight="bold", color=col)

        # Horizontal dividers between Acts
        ax.axhline(5.5, color="#cbd5e1", ls="-", lw=0.9)
        ax.axhline(7.5, color="#cbd5e1", ls="-", lw=0.9)
        ax.set_xlabel("Mean pipes passed (10 seeds, ± 95% CI)")
        ax.set_title(title)
        ax.set_xlim(-2 if cap_val == 59 else -8, cap_val * 1.20)
        ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels)
    fig.tight_layout()
    save_both(fig, "fig2_ladder", out_dir)


def _policy_grid(agent, dxs=(10, 30, 50)):
    """Evaluate Q(flap) - Q(coast) across (dy, vel) averaged over representative pipe dx."""
    dys = np.linspace(-50, 50, 41)
    vels = np.arange(-9, 11)
    grid = np.zeros((len(dys), len(vels)), dtype=np.float64)
    for i, dy in enumerate(dys):
        for j, v in enumerate(vels):
            advs = []
            for dx in dxs:
                obs = np.array([200.0 + dy, float(v), float(dx), 200.0, 200.0], dtype=np.float32)
                q = agent.q_values(obs)
                advs.append(1.0 if q[1] > q[0] else 0.0)
            grid[i, j] = np.mean(advs)
    return dys, vels, grid


def fig3_brain_maps(data, model_dir, out_dir):
    fig = plt.figure(figsize=(11.0, 6.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.22)

    panels = [
        ("tab_shaped_3d", TabularAgent, "(a) Naive Shaped (Breaks at Δy=0)"),
        ("tab_sparse_3d", TabularAgent, "(b) Tabular Sparse Q (Noisy Bins)"),
        ("tile_sarsa_4d", TileCodingAgent, "(c) Tile SARSA(λ) 4D (Smooth Boundary)"),
    ]
    for col_i, (cid, cls, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col_i])
        mpath = os.path.join(model_dir, f"{cid}_seed0.pkl")
        if os.path.exists(mpath):
            ag = cls.load(mpath)
            dys, vels, grid = _policy_grid(ag)
            ax.imshow(
                grid, aspect="auto", origin="upper",
                extent=[vels[0] - 0.5, vels[-1] + 0.5, dys[-1], dys[0]],
                cmap=matplotlib.colors.LinearSegmentedColormap.from_list("flap", ["#38bdf8", "#f8fafc", "#f59e0b"]),
                vmin=0.0, vmax=1.0,
            )
            ax.axhline(7.0, color="#dc2626", ls="--", lw=1.6, label="Δy = +7px safe line")
            ax.axhline(0.0, color="#0f172a", ls=":", lw=0.9, alpha=0.6)
            ax.set_xlabel("Vertical velocity v (px/frame)")
            if col_i == 0:
                ax.set_ylabel("Height relative to gap Δy (px)")
                ax.text(0.03, 0.05, "Blue = Coast  |  Amber = Flap", transform=ax.transAxes,
                        fontsize=7.4, fontweight="bold", color="#0f172a",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9))
            ax.set_title(title, fontsize=9.8)
            if col_i == 2:
                ax.legend(fontsize=7.4, loc="upper right", framealpha=0.92)

    # Bottom row: Greedy evaluation learning curves across training episodes
    ax_curve = fig.add_subplot(gs[1, :])
    show_ids = ["tab_shaped_3d", "tab_pbrs_3d", "tab_sparse_4d", "tab_sparse_3d", "tile_sarsa0_3d", "tile_sarsa0_4d", "tile_sarsa_3d", "tile_sarsa_4d", "tile_qlam_4d"]
    cfg_map = {c["id"]: c for c in data["configs"]}
    for cid in show_ids:
        rs = [r for r in data["runs"] if r["id"] == cid and r["probe_eps"]]
        if not rs:
            continue
        x = np.array(rs[0]["probe_eps"])
        mat = np.array([r["probe_scores"] for r in rs], dtype=np.float64)
        m = mat.mean(axis=0)
        se = stats.sem(mat, axis=0) if len(rs) > 1 else np.zeros_like(m)
        ci = se * float(stats.t.ppf(0.975, len(rs) - 1)) if len(rs) > 1 else np.zeros_like(m)
        col = COLORS.get(cid, "#2563eb")
        lw = 2.4 if cid.startswith("tile_") else 1.7
        ax_curve.plot(x, m, label=cfg_map[cid]["label"], color=col, lw=lw)
        ax_curve.fill_between(x, np.maximum(0, m - ci), np.minimum(59, m + ci), color=col, alpha=0.13)

    ax_curve.axhline(59, color="#94a3b8", ls=":", lw=1.0)
    ax_curve.axhline(10, color="#64748b", ls="--", lw=0.9, alpha=0.7)
    ax_curve.text(120, 11.5, "10-pipe learning speed threshold", fontsize=7.8, color="#475569")
    ax_curve.set_xlabel("Training episodes (Tile-coded agents reach mastery by 2,000 eps; Tabular runs to 5,000 eps)")
    ax_curve.set_ylabel("Greedy score (5 held-out levels)")
    ax_curve.set_title("(d) Learning Speed: Periodic Greedy Evaluation (Mean ± 95% CI over 10 Seeds)")
    ax_curve.set_ylim(-1, 62)
    ax_curve.legend(fontsize=7.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), framealpha=0.95)

    save_both(fig, "fig3_brain_maps", out_dir)


def _trace_episode(agent, seed=EVAL_SEED_START, max_steps=380):
    env = FlappyBirdEnv(reward_mode="sparse", max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    xs, ys, flaps = [0], [float(obs[0])], []
    pipes_seen = [(p[0] - 60, p[1]) for p in env.pipes]
    step = 0
    while True:
        a = agent.act(obs, eps=0.0)
        obs, _, term, trunc, info = env.step(a)
        step += 1
        xs.append(step * PIPE_SPEED)
        ys.append(float(obs[0]))
        if a == 1:
            flaps.append((step * PIPE_SPEED, float(obs[0])))
        if term or trunc:
            return np.array(xs), np.array(ys), flaps, info["score"]


def fig4_evolution_safety(data, model_dir, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Ep 10 -> Ep 500 -> Ep 5000 trajectory on identical level (seed 10_000)
    env_ref = FlappyBirdEnv(reward_mode="sparse", max_steps=400)
    env_ref.reset(seed=EVAL_SEED_START)
    # Generate first 7 pipe positions deterministically for seed 10_000
    rng_pipes = np.random.default_rng(EVAL_SEED_START)
    # Match Gymnasium's np_random by actually stepping a dummy env to read exact gap_ys
    gap_list = [env_ref.pipes[0][1], env_ref.pipes[1][1], env_ref.pipes[2][1]]
    for _ in range(5):
        gap_list.append(env_ref._new_gap())
    for i, g in enumerate(gap_list):
        px = 288 - 60 + i * PIPE_SPACING
        ax1.add_patch(Rectangle((px, 0), PIPE_W, g - GAP / 2, facecolor="#16a34a", edgecolor="#14532d", alpha=0.35))
        ax1.add_patch(Rectangle((px, g + GAP / 2), PIPE_W, 400 - (g + GAP / 2), facecolor="#16a34a", edgecolor="#14532d", alpha=0.35))

    stages = [
        ("tile_sarsa_3d_seed0_ep10.pkl",  "Episode 10 (clueless)",   "#ef4444", ":",  1.8),
        ("tile_sarsa_3d_seed0_ep200.pkl", "Episode 200 (learning)",  "#f59e0b", "--", 2.0),
        ("tile_sarsa_3d_seed0.pkl",       "Episode 2,000 (mastery)", "#10b981", "-",  2.4),
    ]
    for fname, lbl, col, ls, lw in stages:
        fpath = os.path.join(model_dir, fname)
        if os.path.exists(fpath):
            ag = TileCodingAgent.load(fpath)
            xs, ys, flaps, sc = _trace_episode(ag, seed=EVAL_SEED_START, max_steps=340)
            ax1.plot(xs, ys, color=col, ls=ls, lw=lw, label=f"{lbl}")
            ax1.scatter([xs[-1]], [ys[-1]], color=col, s=40, zorder=5)

    ax1.set_xlim(0, 1020)
    ax1.set_ylim(395, 5)
    ax1.set_xlabel("Distance flown on unseen level #10,000 (px)")
    ax1.set_ylabel("Bird vertical position y (px)")
    ax1.set_title("(a) Watching an Agent Grow Up (Same Unseen Level)")
    ax1.legend(fontsize=8, loc="lower right", framealpha=0.92)

    # Panel B: Cliff-Walking Pipe-Edge Safety Margin comparison
    short_names = {
        "tab_sparse_3d": "Tab Q\n3D",
        "tile_sarsa0_3d": "Tile S(0)\n3D",
        "tile_sarsa0_4d": "Tile S(0)\n4D",
        "tile_qlam_4d": "Tile Q(λ)\n4D",
        "tile_sarsa_4d": "Tile S(λ)\n4D",
        "tile_sarsa_3d": "Tile S(λ)\n3D",
    }
    comp_ids = ["tab_sparse_3d", "tile_sarsa0_3d", "tile_sarsa0_4d", "tile_qlam_4d", "tile_sarsa_4d", "tile_sarsa_3d"]
    names, means, cis, cols = [], [], [], []
    for cid in comp_ids:
        vals = [r["eval"]["mean_clearance_px"] for r in data["runs"] if r["id"] == cid and r["eval"]["mean_clearance_px"] > 0]
        if not vals:
            continue
        m = float(np.mean(vals))
        ci = float(stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1)) if len(vals) > 1 else 0.0
        names.append(short_names[cid])
        means.append(m)
        cis.append(ci)
        cols.append(COLORS.get(cid, "#2563eb"))

    x = np.arange(len(names))
    bars = ax2.bar(x, means, yerr=cis, color=cols, alpha=0.88, capsize=4, edgecolor="#0f172a", linewidth=0.7)
    ax2.axhline(data["baselines"]["heuristic"]["mean_clearance_px"], color="#475569", ls="--", lw=1.2,
                label=f"Heuristic ({data['baselines']['heuristic']['mean_clearance_px']:.1f} px)")
    ax2.axhline(SAFE_HALF, color="#94a3b8", ls=":", lw=1.2, label="Max possible (38 px)")
    for b, m in zip(bars, means):
        ax2.text(b.get_x() + b.get_width() / 2, m + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.0)
    ax2.set_ylim(0, 41)
    ax2.set_ylabel("Mean clearance from pipe walls (px)")
    ax2.set_title("(b) Flying Safety Margin Inside Pipes")
    ax2.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig4_evolution_safety", out_dir)


def make_hero_gif(model_dir, out_dir, frames_limit=360):
    """Record a crisp animated GIF of the flagship agent with live Q-advantage HUD."""
    import imageio.v2 as imageio

    mpath = os.path.join(model_dir, "tile_sarsa_4d_seed0.pkl")
    if not os.path.exists(mpath):
        return
    ag = TileCodingAgent.load(mpath)
    env = FlappyBirdEnv(reward_mode="sparse", max_steps=frames_limit, render_mode="rgb_array")
    obs, _ = env.reset(seed=EVAL_SEED_START)
    frames = []
    for _ in range(frames_limit):
        q = ag.q_values(obs)
        a = int(np.argmax(q))
        frame = env.render(hud={"label": "Tile SARSA(λ) 4D", "q_adv": float(q[1] - q[0])})
        frames.append(frame)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    env.close()

    os.makedirs(out_dir, exist_ok=True)
    gif_path = os.path.join(out_dir, "hero_demo.gif")
    # Every 2nd frame at 15 fps = smooth, lightweight (~300KB) GitHub-ready GIF!
    imageio.mimsave(gif_path, frames[::2], fps=15, loop=0)
    print(f"Saved animated hero GIF ({len(frames[::2])} frames) -> {gif_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/runs_full.json")
    p.add_argument("--models", default="models")
    p.add_argument("--out", default="figures")
    args = p.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    fig1_physics_trap(args.out)
    fig2_ladder(data, args.out)
    fig3_brain_maps(data, args.models, args.out)
    fig4_evolution_safety(data, args.models, args.out)
    make_hero_gif(args.models, args.out)
    print(f"All figures written to {args.out}/")


if __name__ == "__main__":
    main()
