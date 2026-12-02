"""Simplified Flappy Bird Gymnasium environment (numerical state + Pygame HUD).

Exact physics constants match the project proposal and Stage 2 progress report:
  - Screen: 288 x 400 px, BIRD_X = 60, BIRD_R = 12
  - Gravity = 1.0, Flap velocity = -9.0 (45 px arc over 9 frames), Max vel = 10.0
  - Pipe width = 52, Gap = 100 (safe half-clearance = 38 px), Speed = 3, Spacing = 150
  - Observation: [bird_y, bird_vel, dx_next, gap_y_next, gap_y_after]
  - Actions: 0 = coast, 1 = flap
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

WIDTH, HEIGHT = 288, 400
BIRD_X, BIRD_R = 60, 12
GRAVITY, FLAP_VEL, MAX_VEL = 1.0, -9.0, 10.0
PIPE_W, GAP, PIPE_SPEED, PIPE_SPACING = 52, 100, 3, 150
GAP_MIN, GAP_MAX = 100, 300
SAFE_HALF = GAP / 2 - BIRD_R  # 38.0 px


class FlappyBirdEnv(gym.Env):
    """Numerical-observation Flappy Bird with sparse, naive shaped, or PBRS rewards."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, reward_mode="sparse", max_steps=3000, gamma=0.99, render_mode=None, track_clearance=False):
        if reward_mode not in {"sparse", "shaped", "pbrs"}:
            raise ValueError("reward_mode must be 'sparse', 'shaped', or 'pbrs'")
        if render_mode not in {None, "human", "rgb_array"}:
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")

        self.reward_mode = reward_mode
        self.max_steps = int(max_steps)
        self.gamma = float(gamma)
        self.render_mode = render_mode
        self.track_clearance = bool(track_clearance)
        self.action_space = spaces.Discrete(2)
        # Bug fix: dx_next reaches -BIRD_R (-12) while the bird is inside a pipe.
        self.observation_space = spaces.Box(
            low=np.array([0.0, -MAX_VEL, -BIRD_R, GAP_MIN, GAP_MIN], dtype=np.float32),
            high=np.array([HEIGHT, MAX_VEL, WIDTH + PIPE_SPACING, GAP_MAX, GAP_MAX], dtype=np.float32),
        )
        self.screen = None
        self.clock = None
        self._font = None
        self._hud = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.bird_y = HEIGHT / 2
        self.bird_vel = 0.0
        self.pipes = [[WIDTH + i * PIPE_SPACING, self._new_gap()] for i in range(3)]
        self.score = 0
        self.steps = 0
        self.trail = []
        return self._obs(), {"score": 0, "inside_pipe": False, "clearance": None}

    def _potential(self):
        return -abs(self.bird_y - self._next_pipes()[0][1]) / GAP

    def step(self, action):
        phi_prev = self._potential() if self.reward_mode == "pbrs" else 0.0

        self.bird_vel = FLAP_VEL if int(action) == 1 else min(self.bird_vel + GRAVITY, MAX_VEL)
        self.bird_y += self.bird_vel
        self.steps += 1
        if self.render_mode is not None:
            self.trail.append((BIRD_X, float(self.bird_y), int(action)))
            if len(self.trail) > 26:
                self.trail.pop(0)

        reward = 0.0
        for pipe in self.pipes:
            prev_right = pipe[0] + PIPE_W
            pipe[0] -= PIPE_SPEED
            if prev_right >= BIRD_X - BIRD_R > pipe[0] + PIPE_W:
                self.score += 1
                reward += 1.0

        if self.pipes[0][0] + PIPE_W < 0:
            self.pipes.pop(0)
            self.pipes.append([self.pipes[-1][0] + PIPE_SPACING, self._new_gap()])

        terminated = self._crashed()
        if terminated:
            reward = -1.0
        elif self.reward_mode == "shaped":
            reward += 0.1 * max(0.0, 1.0 - abs(self.bird_y - self._next_pipes()[0][1]) / GAP)

        if self.reward_mode == "pbrs":
            phi_next = 0.0 if terminated else self._potential()
            reward += self.gamma * phi_next - phi_prev

        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()

        if self.track_clearance:
            inside, clearance = self._pipe_clearance()
            info = {"score": self.score, "inside_pipe": inside, "clearance": clearance}
        else:
            info = {"score": self.score}
        return self._obs(), float(reward), terminated, truncated, info

    def _new_gap(self):
        return float(self.np_random.uniform(GAP_MIN, GAP_MAX))

    def _next_pipes(self):
        p0 = self.pipes[0]
        if p0[0] + PIPE_W >= BIRD_X - BIRD_R:
            return p0, self.pipes[1]
        return self.pipes[1], self.pipes[2]

    def _obs(self):
        nxt, after = self._next_pipes()
        return np.array(
            [self.bird_y, self.bird_vel, nxt[0] + PIPE_W - BIRD_X, nxt[1], after[1]],
            dtype=np.float32,
        )

    def _pipe_clearance(self):
        """Return (is_inside_pipe, px_margin_to_nearest_pipe_wall) for safety analysis."""
        for x, gap_y in self.pipes:
            if x - BIRD_R < BIRD_X < x + PIPE_W + BIRD_R:
                return True, float(SAFE_HALF - abs(self.bird_y - gap_y))
        return False, None

    def _crashed(self):
        if self.bird_y + BIRD_R >= HEIGHT or self.bird_y - BIRD_R <= 0:
            return True
        return any(
            x - BIRD_R < BIRD_X < x + PIPE_W + BIRD_R
            and abs(self.bird_y - gap_y) > SAFE_HALF
            for x, gap_y in self.pipes
        )

    def render(self, hud=None):
        """Render one RGB frame; optional `hud` dict draws live Q-advantage overlay."""
        if self.render_mode == "rgb_array" and os.environ.get("DISPLAY") is None:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        import pygame

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((WIDTH, HEIGHT + 52))
            else:
                self.screen = pygame.Surface((WIDTH, HEIGHT + 52))
            self.clock = pygame.time.Clock()
            self._font = pygame.font.SysFont("consolas", 13, bold=True)

        s = self.screen
        s.fill((20, 32, 54))  # crisp night-sky slate for high visual contrast

        # Subtle next-gap target line & safe corridor band
        nxt, _ = self._next_pipes()
        pygame.draw.rect(
            s, (28, 52, 76), (0, int(nxt[1] - SAFE_HALF), WIDTH, int(2 * SAFE_HALF))
        )
        pygame.draw.line(s, (70, 110, 150), (0, int(nxt[1])), (WIDTH, int(nxt[1])), 1)

        # Pipes
        for x, gap_y in self.pipes:
            top_h = int(gap_y - GAP / 2)
            bot_y = int(gap_y + GAP / 2)
            pygame.draw.rect(s, (34, 165, 95), (int(x), 0, PIPE_W, top_h))
            pygame.draw.rect(s, (20, 115, 65), (int(x), 0, PIPE_W, top_h), 2)
            pygame.draw.rect(s, (34, 165, 95), (int(x), bot_y, PIPE_W, HEIGHT - bot_y))
            pygame.draw.rect(s, (20, 115, 65), (int(x), bot_y, PIPE_W, HEIGHT - bot_y), 2)

        # Motion ghost trail (shifts left by PIPE_SPEED each frame ago)
        n = len(self.trail)
        for i, (_, ty, act) in enumerate(self.trail):
            tx = BIRD_X - (n - 1 - i) * PIPE_SPEED
            if tx > 0:
                col = (245, 158, 11) if act == 1 else (56, 189, 248)
                r = 2 if act == 0 else 4
                pygame.draw.circle(s, col, (int(tx), int(ty)), r)

        # Bird
        pygame.draw.circle(s, (250, 204, 21), (BIRD_X, int(self.bird_y)), BIRD_R)
        pygame.draw.circle(s, (161, 98, 7), (BIRD_X, int(self.bird_y)), BIRD_R, 2)

        # Ground & Telemetry HUD Bar
        pygame.draw.rect(s, (15, 23, 42), (0, HEIGHT, WIDTH, 52))
        pygame.draw.line(s, (51, 65, 85), (0, HEIGHT), (WIDTH, HEIGHT), 2)

        dy = self.bird_y - nxt[1]
        label = (hud or {}).get("label", "Agent")
        line1 = self._font.render(f"{label}  |  Pipes: {self.score}", True, (241, 245, 249))
        s.blit(line1, (10, HEIGHT + 7))

        # Live Q-advantage bar (Flap vs Coast) if provided
        if hud and "q_adv" in hud:
            adv = float(np.clip(hud["q_adv"], -1.5, 1.5)) / 1.5
            bx, by, bw, bh = 10, HEIGHT + 29, 140, 13
            pygame.draw.rect(s, (30, 41, 59), (bx, by, bw, bh))
            mid = bx + bw // 2
            bar_w = int(abs(adv) * (bw // 2))
            if adv >= 0:
                pygame.draw.rect(s, (245, 158, 11), (mid, by, bar_w, bh))
            else:
                pygame.draw.rect(s, (56, 189, 248), (mid - bar_w, by, bar_w, bh))
            pygame.draw.line(s, (226, 232, 240), (mid, by - 1), (mid, by + bh + 1), 1)
            act_txt = "FLAP" if adv > 0 else "COAST"
            col = (245, 158, 11) if adv > 0 else (56, 189, 248)
            t2 = self._font.render(f"{act_txt}  dy={dy:+.0f}", True, col)
            s.blit(t2, (160, HEIGHT + 28))
        else:
            t2 = self._font.render(f"dy={dy:+.0f}px  v={self.bird_vel:+.0f}", True, (148, 163, 184))
            s.blit(t2, (10, HEIGHT + 28))

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None

        return np.transpose(pygame.surfarray.array3d(s), (1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame

            if self.render_mode == "human":
                pygame.display.quit()
            pygame.quit()
            self.screen = None
            self.clock = None
