import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
torch.manual_seed(0)
np.random.seed(0)

# Step 1: Data Generation Module (Task 5: Pixel Pendulum)
# We implement a simple Pendulum-v0 simulator locally to avoid external environment dependencies and network access.
class PendulumEnv:
    def __init__(self):
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.state = None

    def reset(self, theta=None, dt=None):
        if theta is None:
            high = np.array([np.pi, 1.0])
            self.state = np.random.uniform(low=-high, high=high)
        else:
            self.state = np.array([theta, dt])
        return self._get_obs()

    def step(self, u):
        th, thdot = self.state  # th := theta, thdot := dot(theta)

        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        u = np.clip(u, -self.max_torque, self.max_torque)
        
        # Pendulum equation of motion: g*sin(theta) + ...
        newthdot = thdot + (-3.0 * g / (2 * l) * np.sin(th + np.pi) + 3.0 / (m * l ** 2) * u) * dt
        newth = th + newthdot * dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)

        self.state = np.array([newth, newthdot])
        return self._get_obs(), - (th ** 2 + 0.1 * thdot ** 2 + 0.001 * (u ** 2))

    def _get_obs(self):
        # Render a simple 400x400x3 RGB image representing the pendulum
        th, thdot = self.state
        # For a self-contained simulation without rendering libraries, we can construct
        # an analytical RGB frame or simple projection, but let's draw a rudimentary line on a 400x400 canvas.
        canvas = np.ones((400, 400, 3), dtype=np.uint8) * 255
        # Pendulum bob position
        x = int(200 + 100 * np.sin(th))
        y = int(200 - 100 * np.cos(th))
        # Draw rod and bob
        # Simple line drawing or marker: fill pixels around (x, y)
        rr, cc = disk_pixels(y, x, 15, 400, 400)
        canvas[rr, cc] = [0, 0, 255]
        return canvas

def disk_pixels(cx, cy, radius, height, width):
    y, x = np.ogrid[:height, :width]
    dist = (x - cy)**2 + (y - cx)**2
    return np.where(dist <= radius**2)

# Generate trajectories
env = PendulumEnv()
num_trajectories = 200
traj_length = 100

all_frames = []
for _ in range(num_trajectories):
    env.reset(theta=np.random.uniform(-np.pi, np.pi))
    frames = []
    # zero torque action
    for _ in range(traj_length):
        obs = env._get_obs()
        frames.append(obs)
        env.step(0.0)
    all_frames.append(frames)

# Preprocessing: Crop, desaturate, and downsample to 28x28x1
# Since our simulated frame is already 400x400, we convert to grayscale (desaturate), downsample via averaging/interpolation.
processed_frames = []
for traj in all_frames:
    traj_proc = []
    for frame in traj:
        # Desaturate (RGB to grayscale)
        gray = np.dot(frame[..., :3], [0.2989, 0.5870, 0.1140]) # (400, 400)
        # Downsample to 28x28 using simple block averaging
        # 400 / 28 approx 14.28
        h, w = gray.shape
        # Simple resize via slicing/mean or nearest neighbor
        h_idx = np.linspace(0, h - 1, 28).astype(int)
        w_idx = np.linspace(0, w - 1, 28).astype(int)
        small = gray[np.ix_(h_idx, w_idx)]
        # Normalize to [0, 1]
        small = small / 255.0
        traj_proc.append(small)
    processed_frames.append(traj_proc)

# Input Tensor Format: Concatenate each frame with its successor -> batch x 28 x 28 x 2
inputs = []
targets_diff = []
for traj in processed_frames:
    for t in range(len(traj) - 1):
        f_t = traj[t]
        f_next = traj[t+1]
        pair = np.stack([f_t, f_next], axis=-1) # 28 x 28 x 2
        inputs.append(pair)

inputs = np.array(inputs, dtype=np.float32) # N x 28 x 28 x 2

# Split into train and test sets (e.g., 80/20 split)
split_idx = int(0.8 * len(inputs))
train_inputs = inputs[:split_idx]
test_inputs = inputs[split_idx:]

# Step 2 & 3: Baseline Neural Network Module
# Baseline fully-connected neural network (3 layers, 200 hidden units, tanh activations) 
# that takes input (q, p) or latent coordinates and directly predicts time derivatives (dq/dt, dp/dt).
# For the baseline test loss evaluated on Task 5, we train a model mapping flattened frames or features 
# to next frame or state derivatives, or directly predict next frame/state.
# Let's define the baseline network as specified: 3 layers, 200 hidden units, tanh activations.

class BaselineNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# Input dim: 28 * 28 * 2 = 1568
# Output dim: 28 * 28 (predicting next frame or difference)
input_dim = 28 * 28 * 2
output_dim = 28 * 28

model = BaselineNN(input_dim, output_dim)

# Step 4: Training Pipeline
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion = nn.MSELoss()

# Prepare full batch tensors
X_train = torch.tensor(train_inputs[:, :, :, 0].reshape(len(train_inputs), -1), dtype=torch.float32)
# Target can be the next frame (frame t+1)
Y_train = torch.tensor(train_inputs[:, :, :, 1].reshape(len(train_inputs), -1), dtype=torch.float32)

X_test = torch.tensor(test_inputs[:, :, :, 0].reshape(len(test_inputs), -1), dtype=torch.float32)
Y_test = torch.tensor(test_inputs[:, :, :, 1].reshape(len(test_inputs), -1), dtype=torch.float32)

# Training Duration: 2,000 gradient steps
num_steps = 2000
for step in range(num_steps):
    optimizer.zero_grad()
    pred = model(X_train)
    loss = criterion(pred, Y_train)
    loss.backward()
    optimizer.step()

# Step 5: Evaluation & Target Output
# Baseline Test Loss: Mean squared error evaluated on the test set
model.eval()
with torch.no_grad():
    test_pred = model(X_test)
    test_loss = criterion(test_pred, Y_test).item()

# Multiply by 10^3 as per target spec
candidate_result = float(test_loss * 10.0**3)

# Write output JSON
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))