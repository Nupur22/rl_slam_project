import os
import gymnasium as gym
from rl_nav.env import GazeboNavEnv
from stable_baselines3 import PPO

def test_model():
    # 1. Start the environment
    print("Connecting to Gazebo...")
    env = GazeboNavEnv()

    # 2. Load your LATEST model
    # Note: 'ppo_nav_final' is what you saved in your last training session
    model_path = "models/ppo_nav_final"
    
    if not os.path.exists(model_path + ".zip"):
        print(f"Error: {model_path}.zip not found! Checking models folder...")
        print("Files found:", os.listdir("models"))
        return

    model = PPO.load(model_path, env=env)

    # 3. Run test episodes
    for ep in range(5):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0
        
        print(f"--- Starting Episode {ep+1} ---")
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
        
        print(f"Episode {ep+1} Finished. Reward: {total_reward:.2f}")

    env.close()

if __name__ == "__main__":
    test_model()
