# Flappy Bird from first principles: tabular RL, tile coding, eligibility traces

[![Live Interactive Demo](https://img.shields.io/badge/▶%20Live%20Demo-GitHub%20Pages-10b981?style=for-the-badge)](https://v1nayh3g.github.io/flappy-rl-first-principles/)
[![HF Space](https://img.shields.io/badge/🤗%20Interactive%20Space-Live%20AI-f59e0b?style=for-the-badge)](https://huggingface.co/spaces/v1nayh3g/flappy-rl-first-principles)
[![HF Models](https://img.shields.io/badge/🤗%20Checkpoints%20%26%20Data-Hub-3b82f6?style=for-the-badge)](https://huggingface.co/v1nayh3g/flappy-rl-first-principles)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge)](LICENSE)

Plain tabular Q-learning passes about 34 pipes in our Flappy Bird environment. Two textbook changes, tile coding and eligibility traces, raise that to 57 of a possible 59, and to 215 pipes on a 299-pipe endurance course. No neural networks: five NumPy files, CPU only.

<p align="center">
  <img src="figures/hero_demo.gif" alt="Trained Tile-Coded SARSA(λ) agent with live Q-advantage HUD" width="320" />
</p>

*The trained tile-coded $\text{SARSA}(\lambda)$ agent on unseen pipes. The trail is amber when it flaps and blue when it coasts; the HUD shows $Q(\text{flap}) - Q(\text{coast})$. [Watch it or play against it in the browser](https://v1nayh3g.github.io/flappy-rl-first-principles/).*

## Background

This started as Project 4 for CS 654 (Reinforcement Learning). The question was how reward functions and state representations affect tabular RL on Flappy Bird. Several of our early agents failed in odd ways, and each failure turned out to follow from a few lines of the game's physics.

## Why the simple versions fail

The environment uses `FLAP_VEL = -9`, `GRAVITY = 1`, `GAP = 100`, `BIRD_R = 12`.

1. Reward shaping toward the gap center drops the score to 1.24 pipes. One flap rises $\sum_{k=1}^{9} k = 45$ px over 9 frames, but the clearance above the gap center is only $50 - 12 = 38$ px. A flap at the center ($\Delta y = 0$) hits the top pipe on frame 6; the safe window is $\Delta y \in [+7, +38]$ px, below center. The shaped reward peaks at $\Delta y = 0$ and pays about +5.0 per pipe against +1.0 for passing one, so it teaches the bird to flap into the ceiling.
2. Random tie-breaking drops the score from 33.7 to 2.7. A flap lasts 19 frames, so good play coasts about 88% of the time. NumPy's `argmax([0, 0]) = 0` picks "coast" in unvisited states, which happens to be the right default. Random ties flap half the time and the bird climbs into the ceiling.
3. Eligibility traces on their own give 0.01 pipes (`Tabular Q(λ=0.85)`). In a zero-initialized table, a `-1` crash pushed back 20+ frames makes $Q(\text{coast}) < 0 = Q(\text{flap})$ in many states at once. That removes the coasting default and the bird flaps continuously.
4. Adding a fourth feature drops the score from 33.7 to 0.53. Steep drops between pipes need lookahead (`gap_after`), but the extra dimension grows the table 4.7× (12.2k to 57.4k cells), most of them never visited.

<p align="center">
  <img src="figures/fig1_physics_trap.png" alt="First-principles flap trap and steep-drop lookahead physics" width="92%" />
</p>

## Two fixes

We replaced the bins with asymmetric tile coding (8 overlapping, shifted grids; Sutton & Barto §9.5.4) and added replacing eligibility traces ($\lambda = 0.85$, §12.7). Training takes 2.5× fewer episodes (2,000 instead of 5,000), and the agent has 3× fewer parameters (4.0k instead of 12.2k).

- Tile coding alone (`Tile SARSA(λ=0)`) raises the score from 33.72 to 54.13 pipes (82% reach the cap), doubles endurance from 50.6 to 113.2, and brings the 4D version from 0.53 to 50.65.
- Tile coding plus traces (`Tile SARSA(λ=0.85)`) reaches 57.27 of 59 pipes (92% cap hits) and 215.1 of 299 on endurance, which is 4.25× tabular Q's endurance score and 2.65× that of a hand-coded physics heuristic (81.2). It reaches 10 pipes after 500 episodes, 4.75× sooner than tabular Q (2,375).
- On the 4D state, on-policy $\text{SARSA}(\lambda)$ scores 56.36 and off-policy $Q(\lambda)$ 54.05. Watkins's $Q(\lambda)$ cuts its traces on every exploratory action, which hurts early in training. Both agents keep about 25.5 px from pipe walls; the heuristic keeps 22.6 px.

<p align="center">
  <img src="figures/fig2_ladder.png" alt="3-Act experiment ladder: standard 59-pipe cap and 299-pipe endurance" width="92%" />
</p>

## Results

10 seeds per configuration, generated from `results/runs_full.json`. Each agent is evaluated greedily on 20 unseen levels (seeds 10,000–10,019, cap 59 pipes) and 20 unseen endurance levels (seeds 20,000–20,019, cap 299). Every tile-coded configuration beats the tabular Q baseline with $p < 0.001$ (Welch's *t*-test and Mann–Whitney *U*); Cohen's $d$ ranges from +2.31 to +3.51.

| Act | Configuration | Train Eps | Pipes (Cap 59) [95% CI] | IQM | Cap Hits | Endurance (Cap 299) | Wall Margin | Ep to 10 | Non-Zero Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Act 1 | Tabular Q (Sparse, 3D) *(Baseline)* | 5,000 | 33.72 [27.0, 40.4] | 34.5 | 27% | 50.6 | 25.9 px | 2,375 | 12.2k |
| Act 1 | Tabular Q (Naive Shaped, 3D) | 5,000 | 1.24 [1.0, 1.5] | 1.3 | 0% | 1.3 | 23.1 px | — | 11.1k |
| Act 1 | Tabular Q (PBRS, 3D) | 5,000 | 9.05 [6.6, 11.5] | 8.5 | 0% | 7.8 | 24.4 px | — | 9.1k |
| Act 1 | Tabular Q (Random Ties, 3D) | 5,000 | 2.73 [1.5, 4.0] | 2.4 | 0% | 2.6 | 24.8 px | — | 7.7k |
| Act 1 | Tabular Q (Expanded 4D) | 5,000 | 0.53 [0.4, 0.7] | 0.5 | 0% | 0.5 | 25.6 px | — | 57.4k |
| Act 1 | Tabular Q(λ=0.85) (3D) | 5,000 | 0.01 [0.0, 0.0] | 0.0 | 0% | 0.0 | 17.0 px | — | 8.4k |
| Act 2 | Tile SARSA(λ=0) (Basic 3D) | 2,000 | 54.13 [52.2, 56.1] | 54.2 | 82% | 113.2 | 25.2 px | 600 | 3.9k |
| Act 2 | Tile SARSA(λ=0) (Expanded 4D) | 2,000 | 50.65 [47.5, 53.8] | 50.6 | 68% | 83.3 | 25.4 px | 700 | 14.3k |
| Act 2 | Tile SARSA(λ=0.85) (Basic 3D) | 2,000 | 57.27 [56.1, 58.4] | 57.4 | 92% | 215.1 | 25.1 px | 500 | 4.0k |
| Act 2 | Tile SARSA(λ=0.85) (Expanded 4D) | 2,000 | 56.36 [54.3, 58.5] | 57.0 | 87% | 198.9 | 25.5 px | 600 | 15.0k |
| Act 3 | Tile Q(λ=0.85) (Expanded 4D) | 2,000 | 54.05 [50.5, 57.7] | 55.5 | 82% | 213.9 | 25.6 px | 500 | 14.5k |
| Ref | Hand-Coded Physics Heuristic | — | 45.40 | — | 50% | 81.2 | 22.6 px | — | 0 |



## What the agent learned

The greedy policy plotted over $(\Delta y, v)$ puts its flap boundary at $\Delta y = +7$ px, the same limit the physics gives. It never flaps above that line, and flaps below it only when falling.

<p align="center">
  <img src="figures/fig3_brain_maps.png" alt="Policy Brain Maps and learning speed curves" width="92%" />
</p>

One agent at different stages of training, on the same unseen level (`seed = 10,000`):

<p align="center">
  <img src="figures/fig4_evolution_safety.png" alt="Agent evolution Ep 10 to 2000 and flying safety margins" width="92%" />
</p>


## Code

Five files, about 760 lines, written flat in the style of [CleanRL](https://github.com/vwxyzjn/cleanrl):

| File | Contents |
| :--- | :--- |
| [`env.py`](env.py) | Custom Gymnasium `FlappyBirdEnv` (`low[2]=-12` fixed), `sparse`/`shaped`/`pbrs` rewards, Pygame HUD renderer |
| [`agents.py`](agents.py) | `TabularAgent` (Q-learning, SARSA, Watkins's $Q(\lambda)$, $\text{SARSA}(\lambda)$) + pure-NumPy `TileCodingAgent` |
| [`run.py`](run.py) | Frozen evaluation harness (`10,000–10,019` Cap 59 + `20,000–20,019` Cap 299), parallel multi-seed runner |
| [`analyze.py`](analyze.py) | Computes IQM, 95% CIs, Welch/Mann–Whitney *p*-values, Cohen's *d* → emits TSV, Markdown, and LaTeX tables |
| [`viz.py`](viz.py) | Regenerates all 4 vector PDF/PNG figures and `figures/hero_demo.gif` directly from `results/runs_full.json` |


## Reproducing

```bash
pip install -r requirements.txt

# Sanity check (~1 s): Gymnasium check_env and a 50-episode smoke test
python run.py --mode smoke --workers 1

# Full 10-seed benchmark (110 runs, endurance runs, saved seed-0 models)
python run.py --mode full --workers 16

# Rebuild all statistics, tables and figures from the raw JSON
python analyze.py && python viz.py
```


## Authors and references

Brian Porter, Vinayaka Hegde, Sanjana Sasmal and Preston Huynh, for CS 654 Reinforcement Learning, Project 4. MIT license.

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), Ch. 6 (TD Control), Ch. 9.5.4 (Tile Coding), Ch. 12 (Eligibility Traces).
- Ng, Harada & Russell, *Policy Invariance Under Reward Transformations*, ICML 1999.
- Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI 2018.
- Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021 (IQM & CIs).
