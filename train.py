import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env import T1TowerEnv


def train_agent(total_timesteps: int = 250_000, model_save_path: str = "t1_ppo_final"):
    vec_env = make_vec_env(lambda: T1TowerEnv(domain_randomization=True), n_envs=8)

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(pi=[64, 64], vf=[64, 64])
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="cpu"
    )

    print("🚀 PPO 강화학습 시작...")
    model.learn(total_timesteps=total_timesteps)
    model.save(model_save_path)
    print(f"✅ 모델 저장 완료: {model_save_path}.zip")

    eval_env = T1TowerEnv(domain_randomization=False)
    obs, _ = eval_env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(int(action))
        done = terminated or truncated

    print(f"📊 결정론적 환경(2ms 지연) 검증 도달 층수: {info.get('floor')}층")


if __name__ == "__main__":
    train_agent()