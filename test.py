import gymnasium as gym
from stable_baselines3 import PPO

def play():
    env=gym.make("CartPole-v1",render_mode="human")
    policy=PPO.load("ppo_model")
    state,_=env.reset()
    finished=False
    total=0
    while not finished:
        act,_=policy.predict(state,deterministic=True)
        state,r,t,tr,_=env.step(act)
        total+=r
        finished=t or tr
    print(f"Reward: {total}")
    env.close()
if __name__=="__main__":
    play()
