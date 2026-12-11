import gymnasium as gym
from gymnasium import spaces
import numpy as np


class T1TowerEnv(gym.Env):
    """
    Godot 4 WebGL2 실측 좌표계 기반 T1 사옥 쌓기 강화학습 환경
    - 최고 속도 1,850 px/s 및 초저지연(0~12ms) 대응
    - 브라우저 performance.now() 측정 지터(Jitter) 및 가변 주사율(60~144Hz) 반영
    """
    metadata = {"render_modes": []}

    CENTER_X = 270.0
    MIN_X = 113.0
    MAX_X = 427.0
    INITIAL_WIDTH = 160.0
    MIN_WIDTH = 4.0
    MAX_FLOOR = 400
    MAX_SPEED = 1850.0
    SPEED_NORM_DIV = 1850.0

    PERFECT_TOLERANCE = 2.25
    COMBO_START = 3
    WIDTH_RECOVERY = 3.85

    def __init__(self, domain_randomization: bool = True):
        super().__init__()
        self.domain_randomization = domain_randomization

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(6,), dtype=np.float32
        )

        self.np_random = np.random.default_rng()
        self.reset()

    def _get_speed_for_floor(self, floor: int) -> float:
        if self.forced_speed is not None:
            base = self.forced_speed
        elif floor < 15:
            base = 300.0 + (floor - 1) * 14.5
        else:
            base = 500.0 + (floor - 15) * 32.0

        speed = min(base * self.speed_scale, self.MAX_SPEED)
        return float(speed)

    def _advance_x(self, x: float, vx: float, duration: float) -> tuple[float, float]:
        new_x = x + vx * duration
        new_vx = vx

        for _ in range(2):
            if new_x < self.MIN_X:
                new_x = self.MIN_X + (self.MIN_X - new_x)
                new_vx = abs(new_vx)
            elif new_x > self.MAX_X:
                new_x = self.MAX_X - (new_x - self.MAX_X)
                new_vx = -abs(new_vx)
            else:
                break

        return new_x, new_vx

    def _spawn_next_block(self):
        self.moving_w = self.target_w
        speed = self._get_speed_for_floor(self.floor)
        direction = -1.0 if (self.floor % 2 == 1) else 1.0
        self.vx = direction * speed

        if self.domain_randomization and self.np_random.random() < 0.5:
            self.moving_x = float(self.np_random.uniform(self.MIN_X, self.MAX_X))
        else:
            self.moving_x = self.MAX_X if direction < 0 else self.MIN_X

        self.prev_moving_x = float(
            np.clip(self.moving_x - self.vx * self.nominal_dt, self.MIN_X, self.MAX_X)
        )
        self.floor_steps = 0

        travel_span = self.MAX_X - self.MIN_X
        self.max_floor_steps = int((travel_span / max(speed, 150.0)) / self.nominal_dt) + 6

    def _get_obs(self, dt: float) -> np.ndarray:
        noise_m = self.np_random.normal(0.0, 0.15) if self.domain_randomization else 0.0
        noise_t = self.np_random.normal(0.0, 0.05) if self.domain_randomization else 0.0

        obs_moving_x = self.moving_x + noise_m
        obs_target_x = self.target_x + noise_t

        if self.domain_randomization:
            measured_dt = max(0.004, dt + float(self.np_random.normal(0.0, 0.0006)))
            obs_vx = (obs_moving_x - self.prev_moving_x) / measured_dt
            if np.sign(obs_vx) != np.sign(self.vx):
                obs_vx = self.vx
        else:
            obs_vx = self.vx

        dx = (obs_target_x - obs_moving_x) / self.INITIAL_WIDTH
        vx_norm = obs_vx / self.SPEED_NORM_DIV
        w_norm = self.target_w / self.INITIAL_WIDTH
        prev_dx = (obs_target_x - self.prev_moving_x) / self.INITIAL_WIDTH
        dt_norm = dt / (1.0 / 60.0)
        latency_norm = self.base_latency / 0.030

        return np.array([dx, vx_norm, w_norm, prev_dx, dt_norm, latency_norm], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        if self.domain_randomization:
            if self.np_random.random() < 0.5:
                self.base_latency = float(self.np_random.uniform(0.000, 0.004))
            else:
                self.base_latency = float(self.np_random.uniform(0.000, 0.012))

            self.speed_scale = float(self.np_random.uniform(0.95, 1.08))
            self.nominal_dt = float(
                self.np_random.choice([1.0 / 60.0, 1.0 / 75.0, 1.0 / 120.0, 1.0 / 144.0])
            )
            self.forced_speed = (
                float(self.np_random.uniform(300.0, self.MAX_SPEED))
                if self.np_random.random() < 0.40
                else None
            )
            start_floor = int(self.np_random.integers(25, 300)) if self.np_random.random() < 0.50 else 1
        else:
            self.base_latency = 0.002
            self.speed_scale = 1.0
            self.nominal_dt = 1.0 / 60.0
            self.forced_speed = None
            start_floor = 1

        self.floor = start_floor
        self.combo = 0

        if start_floor > 1 and self.domain_randomization:
            self.target_x = float(self.np_random.uniform(220.0, 320.0))
            self.target_w = float(self.np_random.uniform(45.0, self.INITIAL_WIDTH))
        else:
            self.target_x = self.CENTER_X
            self.target_w = self.INITIAL_WIDTH

        self.blocks_history = [(self.target_x, self.target_w, False)]
        self._spawn_next_block()
        return self._get_obs(self.nominal_dt), {"floor": self.floor}

    def step(self, action: int):
        if self.domain_randomization:
            dt = max(0.005, float(self.nominal_dt * self.np_random.uniform(0.92, 1.08)))
        else:
            dt = self.nominal_dt

        self.floor_steps += 1

        if action == 0:
            self.prev_moving_x = self.moving_x
            self.moving_x, self.vx = self._advance_x(self.moving_x, self.vx, dt)

            if self.floor_steps >= self.max_floor_steps:
                return self._get_obs(dt), -5.0, True, False, {"floor": self.floor, "reason": "timeout"}

            return self._get_obs(dt), -0.005, False, False, {"floor": self.floor}

        jitter = float(self.np_random.normal(0.0, 0.0008)) if self.domain_randomization else 0.0
        effective_latency = max(0.0, self.base_latency + jitter)
        land_x, _ = self._advance_x(self.moving_x, self.vx, effective_latency)

        offset = land_x - self.target_x
        abs_offset = abs(offset)

        if abs_offset <= self.PERFECT_TOLERANCE:
            self.combo += 1
            land_x = self.target_x

            if self.combo >= self.COMBO_START:
                new_w = min(self.INITIAL_WIDTH, self.target_w + self.WIDTH_RECOVERY)
            else:
                new_w = self.target_w

            early_bonus = 1.5 if self.floor <= 20 else 0.0
            reward = 5.0 + early_bonus + min(self.combo * 0.25, 2.5)
            is_perfect = True
        else:
            self.combo = 0
            overlap = self.target_w - abs_offset

            if overlap <= self.MIN_WIDTH:
                return self._get_obs(dt), -5.0, True, False, {"floor": self.floor, "reason": "miss"}

            overlap_ratio = overlap / self.target_w
            new_w = overlap
            land_x = self.target_x + (offset / 2.0)

            reward = 0.1 + 1.5 * (overlap_ratio ** 3)
            is_perfect = False

        self.target_x = land_x
        self.target_w = new_w
        self.floor += 1
        self.blocks_history.append((self.target_x, self.target_w, is_perfect))

        if self.floor >= self.MAX_FLOOR:
            return self._get_obs(dt), reward + 20.0, True, False, {"floor": self.floor, "reason": "clear"}

        self._spawn_next_block()
        return self._get_obs(dt), reward, False, False, {"floor": self.floor}