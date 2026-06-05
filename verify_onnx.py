import onnxruntime as ort
import numpy as np

# 1. Load the ONNX model
model_path = "models/ppo_nav_robot.onnx"
session = ort.InferenceSession(model_path)

# 2. Create fake laser scan data (26 values between 0 and 1)
# In RL, these are usually normalized distances
fake_laser_data = np.random.rand(1, 26).astype(np.float32)

# 3. Run inference
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
prediction = session.run([output_name], {input_name: fake_laser_data})

print("--- ONNX Verification ---")
print(f"Input shape: {fake_laser_data.shape}")
print(f"Output (Actions): {prediction[0]}")
print("--------------------------")

if prediction[0].shape == (1, 2):
    print("✅ VERIFIED: Model accepts 26 inputs and returns 2 velocity commands.")
else:
    print("❌ ERROR: Unexpected output shape!")
