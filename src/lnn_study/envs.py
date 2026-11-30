"""Continuous-force Gym cart-pole dynamics with explicit, replayable disturbances."""
from __future__ import annotations

import copy
import math

import gymnasium as gym
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
import numpy as np
from scipy.linalg import solve_discrete_are
from stable_baselines3.common.vec_env import VecEnv

Q = np.diag([2., 1., 20., 2.])
R = 0.05
ANGLE_LIMIT = math.radians(12)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _gym_dynamics(dt):
    dynamics = CartPoleEnv()
    dynamics.tau = dt
    dynamics.kinematics_integrator = "semi-implicit"
    # The study wrapper supplies task-specific termination and rewards.
    dynamics.x_threshold = dynamics.theta_threshold_radians = np.inf
    return dynamics


def transition(state, force, dt=0.02, *, dynamics=None):
    """Gymnasium's CartPoleEnv physics, adapted to a continuous signed force.

    Gym chooses force sign through its discrete action and magnitude through
    force_mag. Reading state preserves float64 precision for LQR linearization.
    """
    dynamics = _gym_dynamics(dt) if dynamics is None else dynamics
    dynamics.state, dynamics.force_mag, dynamics.tau = tuple(state), abs(float(force)), dt
    dynamics.step(int(force >= 0))
    result = np.asarray(dynamics.state, dtype=np.float64)
    result[2] = wrap(result[2])
    return result


def observation(state, task):
    x, v, theta, omega = state
    return np.asarray([x, v, wrap(theta), omega] if task == "balance" else [x, v, np.sin(theta), np.cos(theta), omega], dtype=np.float32)


class CartPole(gym.Env):
    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, task="balance", horizon=500, dt=0.02, force_limit=10., disturbance=5., pulse_duration=3):
        if task not in ("balance", "swingup"):
            raise ValueError(task)
        self.task, self.horizon, self.dt = task, horizon, dt
        self.force_limit, self.disturbance, self.pulse_duration = force_limit, disturbance, pulse_duration
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (4 if task == "balance" else 5,), dtype=np.float32)
        self.dynamics = _gym_dynamics(dt)
        self.state, self.t, self.pulses = np.zeros(4), 0, []
        self.ended = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.state = self.np_random.uniform(-0.05, 0.05, 4)
        if self.task == "swingup":
            self.state[2] = wrap(np.pi + self.state[2])
        if "state" in options:
            self.state = np.asarray(options["state"], dtype=np.float64).copy()
        self.t, self.ended = 0, False
        # Disjoint windows guarantee separated pulses, even in short smoke episodes.
        windows = ((0.15, 0.35), (0.55, 0.75)) if self.task == "balance" else ((0.6, 0.72), (0.82, 0.9))
        self.pulses = [(int(self.np_random.integers(max(1, int(lo*self.horizon)), max(2, int(hi*self.horizon)))),
                        float(self.np_random.choice([-1, 1]) * self.disturbance)) for lo, hi in windows]
        if "pulses" in options:
            self.pulses = [tuple(p) for p in options["pulses"]]
        return observation(self.state, self.task), self.info(0., 0.)

    def info(self, force, disturbance):
        return {"state": self.state.copy(), "step": self.t, "force": force,
                "disturbance": disturbance, "pulses": list(self.pulses)}

    def step(self, action):
        if self.ended:
            raise RuntimeError("Reset after termination or truncation")
        action = float(np.asarray(action).reshape(-1)[0])
        if not np.isfinite(action):
            raise ValueError("Action must be finite")
        a = np.clip(action, -1., 1.)
        force = float(a * self.force_limit)
        external = sum(f for start, f in self.pulses if start <= self.t < start + self.pulse_duration)
        self.state = transition(self.state, force + external, self.dt, dynamics=self.dynamics)
        self.t += 1
        x, v, theta, omega = self.state
        terminated = bool(abs(x) > 2.4 or (self.task == "balance" and abs(wrap(theta)) > ANGLE_LIMIT))
        truncated = bool(self.t >= self.horizon and not terminated)
        reward = max(0., 1 - .05 * (self.state @ Q @ self.state) - .05 * a*a) if self.task == "balance" else max(0., .5*(1+np.cos(theta)) - .1*x*x - .01*omega*omega - .05*a*a)
        self.ended = terminated or truncated
        return observation(self.state, self.task), float(reward), terminated, truncated, self.info(force, external)

    def close(self):
        self.dynamics.close()

    def snapshot(self):
        return {"state": self.state.copy(), "t": self.t, "pulses": self.pulses,
                "ended": self.ended, "rng": copy.deepcopy(self.np_random.bit_generator.state)}

    def restore(self, data):
        self.state, self.t = data["state"].copy(), data["t"]
        self.pulses, self.ended = copy.deepcopy(data["pulses"]), data["ended"]
        self.np_random.bit_generator.state = data["rng"]


class GymVectorEnv(VecEnv):
    """Gymnasium SyncVectorEnv with SB3's reset/terminal-observation API.

    Gymnasium 0.29 resets finished environments during step. SB3 needs the
    pre-reset observation and a timeout flag to bootstrap truncated episodes.
    """
    def __init__(self, task, env_config, n_envs):
        self.vector = gym.vector.SyncVectorEnv([lambda: CartPole(task, **env_config) for _ in range(n_envs)])
        super().__init__(n_envs, self.vector.single_observation_space, self.vector.single_action_space)

    def _infos(self, infos):
        return [{key: value[i] for key, value in infos.items()
                 if not key.startswith("_") and infos.get("_"+key, np.ones(self.num_envs, dtype=bool))[i]}
                for i in range(self.num_envs)]

    def reset(self):
        if any(option != self._options[0] for option in self._options):
            raise ValueError("Gym vector reset requires the same options for every environment")
        observations, infos = self.vector.reset(seed=self._seeds, options=self._options[0] or None)
        self.reset_infos = self._infos(infos)
        self._reset_seeds()
        self._reset_options()
        return observations

    def step_async(self, actions):
        self.vector.step_async(actions)

    def step_wait(self):
        observations, rewards, terminated, truncated, raw_infos = self.vector.step_wait()
        infos = self._infos(raw_infos)
        for i, info in enumerate(infos):
            info["TimeLimit.truncated"] = bool(truncated[i] and not terminated[i])
            if terminated[i] or truncated[i]:
                terminal_observation = info.pop("final_observation")
                final_info = info.pop("final_info")
                self.reset_infos[i] = info.copy()
                infos[i] = {**final_info, "terminal_observation": terminal_observation,
                            "TimeLimit.truncated": bool(truncated[i] and not terminated[i])}
        return observations, rewards, terminated | truncated, infos

    def close(self):
        self.vector.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.vector.envs[i], attr_name) for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        for i in self._get_indices(indices):
            setattr(self.vector.envs[i], attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self.vector.envs[i], method_name)(*method_args, **method_kwargs) for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        from stable_baselines3.common.env_util import is_wrapped
        return [is_wrapped(self.vector.envs[i], wrapper_class) for i in self._get_indices(indices)]

    def snapshot(self):
        return {"environments": [env.snapshot() for env in self.vector.envs],
                "vector": {key: copy.deepcopy(getattr(self.vector, key))
                           for key in ("observations", "_rewards", "_terminateds", "_truncateds")},
                "reset_infos": copy.deepcopy(self.reset_infos), "seeds": self._seeds.copy(),
                "options": copy.deepcopy(self._options)}

    def restore(self, snapshot):
        for env, state in zip(self.vector.envs, snapshot["environments"]):
            env.restore(state)
        for key, value in snapshot["vector"].items():
            setattr(self.vector, key, copy.deepcopy(value))
        self.reset_infos = copy.deepcopy(snapshot["reset_infos"])
        self._seeds, self._options = snapshot["seeds"].copy(), copy.deepcopy(snapshot["options"])


class Reference:
    """Numerically linearized discrete LQR plus energy pumping to a capture region."""
    def __init__(self, task, dt=.02, force_limit=10.):
        self.task, self.dt, self.force_limit = task, dt, force_limit
        eps = 1e-5
        A = np.column_stack([(transition(np.eye(4)[i]*eps, 0, dt) - transition(-np.eye(4)[i]*eps, 0, dt))/(2*eps) for i in range(4)])
        B = ((transition(np.zeros(4), eps, dt) - transition(np.zeros(4), -eps, dt))/(2*eps))[:, None]
        P = solve_discrete_are(A, B, Q, np.array([[R]]))
        self.gain = np.linalg.solve(np.array([[R]]) + B.T @ P @ B, B.T @ P @ A)[0]

    def __call__(self, state):
        x, v, theta, omega = state
        theta = wrap(theta)
        if self.task == "balance" or (abs(theta) < .6 and abs(omega) < 3):
            force = -self.gain @ np.array([x, v, theta, omega])
        else:
            # Rod inertia about the pivot: (4/3)*m*l². Zero energy at upright.
            energy = .5 * ((4/3)*.1*.5**2) * omega**2 + .1*9.8*.5*(np.cos(theta)-1)
            force = np.clip(80 * energy * omega * np.cos(theta), -7, 7) - x - v
            if abs(omega) < .005 and abs(abs(theta)-np.pi) < .05:
                force += 1.  # break the exactly hanging equilibrium deterministically
        return np.array([np.clip(force / self.force_limit, -1, 1)], dtype=np.float32)
