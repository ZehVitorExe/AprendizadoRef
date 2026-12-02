import os
import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import gym_super_mario_bros
from gym_super_mario_bros.actions import RIGHT_ONLY
from nes_py.wrappers import JoypadSpace

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.callbacks import BaseCallback


class MarioGymnasiumEnv(gym.Env):
    """
    Adaptador nativo de Gymnasium para o ambiente legado gym-super-mario-bros / nes-py.
    Unifica compatibilidade de API (reset/step) e pré-processamento visual (84x84 grayscale).
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, env_id="SuperMarioBros-v3"):
        super().__init__()
        raw_env = gym_super_mario_bros.make(env_id)
        # Remove o TimeLimit legado do Gym que causa ValueError (expected 5, got 4)
        raw_env = raw_env.unwrapped
        # Mapeia ações discretas para andar/pular à direita
        self.env = JoypadSpace(raw_env, RIGHT_ONLY)

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(self.env.action_space.n)

    def _preprocess(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=-1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # JoypadSpace.reset() não aceita seed nem options
        obs = self.env.reset()
        return self._preprocess(obs), {}

    def step(self, action):
        result = self.env.step(int(action))
        if len(result) == 4:
            obs, reward, done, info = result
            terminated = bool(done)
            truncated = False
        else:
            obs, reward, terminated, truncated, info = result

        return self._preprocess(obs), float(reward), terminated, truncated, info

    def render(self):
        return self.env.render(mode="rgb_array")

    def close(self):
        self.env.close()


class TrainAndLoggingCallback(BaseCallback):
    def __init__(self, check_freq, save_path, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            model_path = os.path.join(self.save_path, f"best_model_{self.n_calls}")
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"[Checkpoint] Modelo salvo em: {model_path}")
        return True


def main():
    log_dir = "./mario_logs/"
    os.makedirs(log_dir, exist_ok=True)

    print("Inicializando ambiente nativo Gymnasium...")
    env = DummyVecEnv([lambda: MarioGymnasiumEnv("SuperMarioBros-v3")])
    env = VecFrameStack(env, n_stack=4, channels_order="last")

    print("Configurando a Rede Neural (PPO)...")
    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=64,
    )

    callback = TrainAndLoggingCallback(check_freq=10000, save_path=log_dir)

    print("Iniciando o treinamento...")
    model.learn(total_timesteps=50000, callback=callback)

    model.save("mario_ppo_final")
    env.close()
    print("Treinamento finalizado e modelo salvo com sucesso!")


if __name__ == "__main__":
    main()