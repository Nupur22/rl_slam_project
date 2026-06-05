from rl_nav.env import GazeboNavEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import os

# Create folder to save models
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Create environment
env = GazeboNavEnv()

# Save model every 10,000 steps
checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path="./models/",
    name_prefix="ppo_nav"
)

# Load existing model and continue training
print("Loading existing model...")
model = PPO.load("models/ppo_nav_final", env=env)

print("Continuing training for 100,000 more steps...")
model.learn(
    total_timesteps=100_000,
    callback=checkpoint_callback,
    progress_bar=True,
    reset_num_timesteps=False
)

# Save final model
model.save("models/ppo_nav_final")
print("Training complete! Model saved.")
env.close()
