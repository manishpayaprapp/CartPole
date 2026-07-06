import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy

def train_agent():
    log_path="logs"
    os.makedirs(log_path,exist_ok=True)
    environment=Monitor(gym.make("CartPole-v1"),log_path)
    agent=PPO(policy="MlpPolicy",env=environment,verbose=1,learning_rate=0.0003,n_steps=2048)
    print("Training...")
    agent.learn(total_timesteps=50000)
    agent.save("ppo_model")
    x,y=ts2xy(load_results(log_path),"timesteps")
    if len(y)>9:
        kernel=np.full(10,0.1)
        y=np.convolve(y,kernel,mode="valid")
        x=x[9:]
    fig=plt.figure(figsize=(8,5))
    plt.plot(x,y)
    plt.xlabel("Timesteps")
    plt.ylabel("Reward")
    plt.title("PPO Training Curve")
    plt.tight_layout()
    fig.savefig("learning_curve.png")
if __name__=="__main__":
    train_agent()
