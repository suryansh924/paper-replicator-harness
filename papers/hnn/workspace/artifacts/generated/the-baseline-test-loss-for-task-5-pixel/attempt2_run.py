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

    def reset(self, theta=None):
        if theta is None:
            high = np.array([np.pi, 1.0])
            self.state = np.random.uniform(low=-high, high=high)
        else:
            self.state = np.array([theta, 0.0])
        return self._get_obs()

    def step(self, u):
        th, thdot = self.state  # th := theta, thdot := dot(theta)

        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        u = np.clip(u, -self.max_torque, self.max_torque)
        
        # Pendulum equation of motion
        newthdot = thdot + (-3.0 * g / (2 * l) * np.sin(th + np.pi) + 3.0 / (m * l ** 2) * u) * dt
        newth = th + newthdot * dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)

        self.state = np.array([newth, newthdot])
        return self._get_obs(), - (th ** 2 + 0.1 * thdot ** 2 + 0.001 * (u ** 2))

    def _get_obs(self):
        th, thdot = self.state
        canvas = np.ones((400, 400, 3), dtype=np.uint8) * 255
        x = int(200 + 100 * np.sin(th))
        y = int(200 - 100 * np.cos(th))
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
processed_frames = []
for traj in all_frames:
    traj_proc = []
    for frame in traj:
        gray = np.dot(frame[..., :3], [0.2989, 0.5870, 0.1140])
        h, w = gray.shape
        h_idx = np.linspace(0, h - 1, 28).astype(int)
        w_idx = np.linspace(0, w - 1, 28).astype(int)
        small = gray[np.ix_(h_idx, w_idx)]
        small = small / 255.0
        traj_proc.append(small)
    processed_frames.append(traj_proc)

# Input Tensor Format: Concatenate each frame with its successor -> batch x 28 x 28 x 2
inputs = []
for traj in processed_frames:
    for t in range(len(traj) - 1):
        f_t = traj[t]
        f_next = traj[t+1]
        pair = np.stack([f_t, f_next], axis=-1)
        inputs.append(pair)

inputs = np.array(inputs, dtype=np.float32)

# Split into train and test sets (80/20 split)
split_idx = int(0.8 * len(inputs))
train_inputs = inputs[:split_idx]
test_inputs = inputs[split_idx:]

# Step 2 & 3: Baseline Neural Network Module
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

input_dim = 28 * 28 * 2
output_dim = 28 * 28

model = BaselineNN(input_dim, output_dim)

# Step 4: Training Pipeline
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion = nn.MSELoss()

X_train = torch.tensor(train_inputs[:, :, :, 0].reshape(len(train_inputs), -1), dtype=torch.float32)
Y_train = torch.tensor(train_inputs[:, :, :, 1].reshape(len(train_inputs), -1), dtype=torch.float32)

X_test = torch.tensor(test_inputs[:, :, :, 0].reshape(len(test_inputs), -1), dtype=torch.float32)
Y_test = torch.tensor(test_inputs[:, :, :, 1].reshape(len(test_inputs), -1), dtype=torch.float32)

num_steps = 2000
for step in range(num_steps):
    optimizer.zero_grad()
    pred = model(X_train)
    loss = criterion(pred, Y_train)
    loss.backward()
    optimizer.step()

# Step 5: Evaluation & Target Output
model.eval()
with torch.no_grad():
    test_pred = model(X_test)
    test_loss = criterion(test_pred, Y_test).item()

candidate_result = float(test_loss * 10.0**3)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))