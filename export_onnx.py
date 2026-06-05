import torch
import torch.nn as nn
from stable_baselines3 import PPO

# 1. Load the model
model_path = "models/ppo_nav_final"
model = PPO.load(model_path)
model.policy.eval()

# 2. Create a "Stupid Simple" wrapper that only contains the raw layers
class RawActionNet(nn.Module):
    def __init__(self, policy):
        super().__init__()
        # Extract the exact feature extractor and policy network parts
        self.features_extractor = policy.features_extractor
        self.mlp_extractor = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, observation):
        # Manually perform the forward pass through the layers
        features = self.features_extractor(observation)
        latent_pi = self.mlp_extractor(features)
        return self.action_net(latent_pi)

# 3. Initialize the raw model
raw_model = RawActionNet(model.policy)
raw_model.eval()

# 4. Prepare dummy input (batch_size=1, observation_dim=26)
observation_size = model.observation_space.shape[0]
dummy_input = torch.randn(1, observation_size)

# 5. Export using the "Training" mode trace (legacy style) which is more stable for SB3
export_path = "models/ppo_nav_robot.onnx"

torch.onnx.export(
    raw_model,
    dummy_input,
    export_path,
    opset_version=12,  # Opset 12 is the most stable for ROS2/TensorRT
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print(f"CLEAN EXPORT SUCCESSFUL: {export_path}")
