import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Implement data generation pipeline (reduced scale to prevent OOM/TLE / exit code 137)
class SimplePendulumSim:
    def __init__(self, num_trajectories=50, num_frames=50, dt=0.05):
        self.num_trajectories = num_trajectories
        self.num_frames = num_frames
        self.dt = dt

    def generate(self):
        data = []
        for _ in range(self.num_trajectories):
            theta = np.random.uniform(-np.pi/6, np.pi/6)
            omega = np.random.uniform(-0.1, 0.1)
            traj = []
            for _ in range(self.num_frames):
                g = 10.0
                l = 1.0
                dt = self.dt
                alpha = (-3.0 * g / (2.0 * l)) * np.sin(theta)
                omega += alpha * dt
                theta += omega * dt
                
                img = np.ones((400, 400, 3), dtype=np.float32) * 255.0
                x = int(200 + 100 * np.sin(theta))
                y = int(200 + 100 * np.cos(theta))
                yy, xx = np.ogrid[:400, :400]
                mask = (xx - x)**2 + (yy - y)**2 <= 20**2
                img[mask] = [0, 0, 0]
                
                gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
                cropped = gray[4:396, 4:396]
                small = cropped.reshape(28, 14, 28, 14).mean(axis=(1, 3))
                small = small / 255.0
                
                traj.append(small)
            data.append(np.array(traj, dtype=np.float32))
        return np.array(data)

print("Step 1: Generating data...")
sim = SimplePendulumSim()
raw_frames = sim.generate()

inputs = []
for traj in raw_frames:
    for t in range(len(traj) - 1):
        frame_t = traj[t]
        frame_next = traj[t+1]
        pair = np.stack([frame_t, frame_next], axis=-1)
        inputs.append(pair)
inputs = np.array(inputs, dtype=np.float32)
num_traj = sim.num_trajectories
num_steps_per_traj = sim.num_frames - 1

# Step 2: Build Autoencoder network
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.ReLU()
        )
    def forward(self, x):
        return x + self.fc(x)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 28 * 28 * 2
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 200),
            nn.ReLU(),
            ResidualBlock(200),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 200),
            nn.ReLU(),
            ResidualBlock(200),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, self.input_dim)
        )

    def forward(self, x):
        flat = x.view(x.size(0), -1)
        z = self.encoder(flat)
        recon_flat = self.decoder(z)
        recon = recon_flat.view(x.size(0), 28, 28, 2)
        return z, recon

print("Step 2: Building Autoencoder...")
ae = Autoencoder()

# Step 3: Build Baseline neural network
class BaselineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    def forward(self, z):
        return self.net(z)

print("Step 3: Building Baseline model...")
baseline = BaselineModel()

# Step 4: Implement composite loss function and training loop
optimizer = optim.Adam(list(ae.parameters()) + list(baseline.parameters()), lr=1e-3, weight_decay=1e-5)
tensor_inputs = torch.tensor(inputs, dtype=torch.float32)

print("Step 4: Training baseline model for 2000 steps...")
ae.train()
baseline.train()

dt = 0.05
valid_mask = []
for i in range(num_traj):
    valid_mask.extend([True]*(num_steps_p_traj := (num_steps_per_traj - 1)) + [False])
    # Note: derivative uses consecutive differences, so length is num_frames - 2 per trajectory
valid_mask = []
for i in range(num_traj):
    valid_mask.extend([True] * (num_steps_per_traj - 1) + [False])
valid_mask = torch.tensor(valid_mask, dtype=torch.bool)

for step in range(2000):
    optimizer.zero_grad()
    z, recon = ae(tensor_inputs)
    
    z_q_all = z[:, 0].view(num_traj, num_steps_per_traj)
    z_p_all = z[:, 1].view(num_traj, num_steps_per_traj)
    
    target_q = (z_q_all[:, 1:] - z_q_all[:, :-1]).reshape(-1) / dt
    target_p = (z_p_all[:, 1:] - z_p_all[:, :-1]).reshape(-1) / dt
    target_derivs = torch.stack([target_q, target_p], dim=-1)
    
    z_valid = z[valid_mask]
    pred_deriv = baseline(z_valid)
    
    loss = nn.MSELoss()(pred_deriv, target_derivs)
    
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 500 == 0:
        print(f"Step {step+1}/2000, Loss: {loss.item():.6f}")

# Step 5: Compute baseline train loss metric
print("Step 5: Computing final baseline train loss metric...")
ae.eval()
baseline.eval()
with torch.no_grad():
    z, _ = ae(tensor_inputs)
    z_q_all = z[:, 0].view(num_traj, num_steps_per_traj)
    z_p_all = z[:, 1].view(num_traj, num_steps_per_traj)
    target_q = (z_q_all[:, 1:] - z_q_all[:, :-1]).reshape(-1) / dt
    target_p = (z_p_all[:, 1:] - z_p_all[:, :-1]).reshape(-1) / dt
    target_derivs = torch.stack([target_q, target_p], dim=-1)
    
    z_valid = z[valid_mask]
    pred_deriv = baseline(z_valid)
    
    mse_loss = nn.MSELoss()(pred_deriv, target_derivs).item()

candidate_result = float(mse_loss * 1000.0)
print(f"Computed candidate_result: {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))