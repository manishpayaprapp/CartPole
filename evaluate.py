from pathlib import Path
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

def evaluate():
    if not Path("ppo_model.zip").exists():
        print("Model file not found")
        return
    env=Monitor(gym.make("CartPole-v1"))
    model=PPO.load("ppo_model")
    mean,std=evaluate_policy(model,env,n_eval_episodes=100,deterministic=True)
    text=f"CartPole Evaluation\nEpisodes: 100\nAverage Reward: {mean:.2f}\nStd Dev: {std:.2f}\n"
    Path("evaluation_report.txt").write_text(text)
    print(text)
if __name__=="__main__":
    evaluate()
