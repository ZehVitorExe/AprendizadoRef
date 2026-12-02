import os
import glob
import time
import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import gym_super_mario_bros
from gym_super_mario_bros.actions import RIGHT_ONLY
from nes_py.wrappers import JoypadSpace

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


class MarioGymnasiumEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, env_id="SuperMarioBros-v3"):
        super().__init__()
        raw_env = gym_super_mario_bros.make(env_id).unwrapped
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


def carregar_modelo_disponivel():
    if os.path.exists("mario_ppo_final.zip"):
        return "mario_ppo_final"

    checkpoints = sorted(
        glob.glob("./mario_logs/best_model_*.zip"),
        key=lambda x: int(x.split("_")[-1].replace(".zip", "")),
    )
    if checkpoints:
        return checkpoints[-1].replace(".zip", "")

    raise FileNotFoundError(
        "Nenhum modelo encontrado ('mario_ppo_final.zip' ou './mario_logs/best_model_*.zip')."
    )


def main():
    modelo_path = carregar_modelo_disponivel()
    print(f"Carregando modelo: {modelo_path}.zip")

    env = DummyVecEnv([lambda: MarioGymnasiumEnv("SuperMarioBros-v3")])
    env = VecFrameStack(env, n_stack=4, channels_order="last")

    model = PPO.load(modelo_path, env=env)

    num_episodios = 5
    historico_metricas = []

    print("Iniciando demonstração visual... (Pressione 'q' na janela do jogo para encerrar)")

    for ep in range(1, num_episodios + 1):
        obs = env.reset()
        done = False
        recompensa_total = 0.0
        passos = 0
        max_x = 0
        chegou_bandeira = False

        while not done:
            # deterministic=False evita que o agente fique preso eternamente em um obstáculo
            action, _ = model.predict(obs, deterministic=False)
            obs, rewards, dones, infos = env.step(action)

            recompensa_total += float(rewards[0])
            passos += 1
            done = bool(dones[0])

            info = infos[0]
            x_atual = info.get("x_pos", 0)
            if x_atual > max_x:
                max_x = x_atual
            if info.get("flag_get", False):
                chegou_bandeira = True

            # Renderiza o quadro colorido original em uma janela ampliada
            frame_rgb = env.envs[0].render()
            if frame_rgb is not None:
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                frame_ampliado = cv2.resize(
                    frame_bgr, (640, 600), interpolation=cv2.INTER_NEAREST
                )

                cv2.putText(
                    frame_ampliado,
                    f"Ep: {ep}/{num_episodios} | X: {x_atual} | Recompensa: {recompensa_total:.0f}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("Super Mario Bros - Agente PPO", frame_ampliado)

                # Controla a velocidade de exibição (~60 FPS)
                if cv2.waitKey(15) & 0xFF == ord("q"):
                    env.close()
                    cv2.destroyAllWindows()
                    return

        historico_metricas.append((ep, passos, recompensa_total, max_x, chegou_bandeira))
        print(
            f"Episódio {ep}: Passos={passos} | Recompensa={recompensa_total:.2f} | "
            f"Distância Máx (X)={max_x} | Fase Concluída={chegou_bandeira}"
        )

    env.close()
    cv2.destroyAllWindows()

    print("\n--- Resumo para o Relatório ---")
    media_x = np.mean([m[3] for m in historico_metricas])
    media_rew = np.mean([m[2] for m in historico_metricas])
    print(f"Distância média percorrida (eixo X): {media_x:.1f} pixels")
    print(f"Recompensa média por episódio: {media_rew:.2f}")


if __name__ == "__main__":
    main()