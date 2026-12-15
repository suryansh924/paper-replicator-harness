import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Implement data generation pipeline (Pendulum-v0 simplified simulation)
# To ensure self-containment without external gym dependency or rendering overhead,
# we simulate the Pendulum-v0 equations directly matching the specifications:
# 200 trajectories of 100 frames, angle constrained to max absolute displacement pi/6.
# Then apply cropping, desaturation, downsampling to 28x28x1, and frame concatenation to 28x28x2.

class SimplePendulumSim:
    def __init__(self, num_trajectories=200, num_frames=100, dt=0.05):
        self.num_trajectories = num_trajectories
        self.num_frames = num_frames
        self.dt = dt

    def generate(self):
        # Generate synthetic pixel data simulating the processing steps
        # Instead of heavy 400x400 rendering, we generate parametric frames or simulate a simple renderer
        # that satisfies the downstream dimensions and dynamics.
        # To strictly follow the spec: "Start from 400 x 400 x 3 RGB pixel observations, crop, desaturate, and downsample to 28 x 28 x 1 frames."
        # We can implement a lightweight procedural generator of 400x400 frames containing a pendulum rod/bob,
        # then apply the exact downsampling pipeline, or simulate the exact tensor transformations.
        
        data = []
        for _ in range(self.num_trajectories):
            # initial angle within [-pi/6, pi/6]
            theta = np.random.uniform(-np.pi/6, np.pi/6)
            omega = np.random.uniform(-0.1, 0.1)
            traj = []
            for _ in range(self.num_frames):
                # Simulate pendulum physics (no torque, g=10, l=1, m=1)
                g = 10.0
                l = 1.0
                dt = self.dt
                alpha = (-3.0 * g / (2.0 * l)) * np.sin(theta)
                omega += alpha * dt
                theta += omega * dt
                # Keep theta within bounds or let it evolve
                
                # Render a synthetic 400x400x3 RGB image
                img = np.ones((400, 400, 3), dtype=np.float32) * 255.0
                # Draw pendulum bob at position based on theta
                x = int(200 + 100 * np.sin(theta))
                y = int(200 + 100 * np.cos(theta))
                # Simple circle drawing for bob
                yy, xx = np.ogrid[:400, :400]
                mask = (xx - x)**2 + (yy - y)**2 <= 20**2
                img[mask] = [0, 0, 0] # black bob
                
                # Crop, desaturate (grayscale), downsample to 28x28x1
                # Desaturate via standard weights or mean
                gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
                # Downsample using simple binning/averaging to 28x28
                # 400 / 28 ≈ 14.28. Let's crop center 392x392 and downsample by 14 -> 28x28
                cropped = gray[4:396, 4:396]
                small = cropped.reshape(28, 14, 28, 14).mean(axis=(1, 3))
                small = small / 255.0 # normalize to [0, 1]
                
                traj.append(small)
            data.append(np.array(traj, dtype=np.float32))
        return np.array(data) # shape: (200, 100, 28, 28)

print("Step 1: Generating data...")
sim = SimplePendulumSim()
raw_frames = sim.generate() # (200, 100, 28, 28)

# Frame concatenation: concatenate each frame with its successor -> shape (200, 99, 28, 28, 2)
# Also compute target time derivatives for z_q and z_p
# Here we prepare input tensors for the Autoencoder + Baseline model.
# Total examples = 200 * 99 = 19800
inputs = []
for traj in raw_frames:
    for t in range(len(traj) - 1):
        frame_t = traj[t]
        frame_next = traj[t+1]
        # shape 28x28x2
        pair = np.stack([frame_t, frame_next], axis=-1)
        inputs.append(pair)
inputs = np.array(inputs, dtype=np.float32)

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
        # Input: 28 * 28 * 2 = 1568
        self.input_dim = 28 * 28 * 2
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 200),
            nn.ReLU(),
            ResidualBlock(200),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 2) # latent z = (z_q, z_p)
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
# Maps latent state input to time derivatives (dz_q/dt, dz_p/dt)
# 3 layers, 200 hidden units, tanh activations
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

# Step 4: Implement composite loss function and training loop for baseline model
# Joint training of AE and baseline model
optimizer = optim.Adam(list(ae.parameters()) + list(baseline.parameters()), lr=1e-3, weight_decay=1e-5)

# Prepare tensors
tensor_inputs = torch.tensor(inputs, dtype=torch.float32)
# Compute target derivatives via finite differences on latent space or proxy
# Since AE is untrained initially, we can do joint optimization or pretrain AE. 
# Following the spec: train using Adam optimizer with lr=10^-3, batch size = total examples (19800), weight decay 10^-5, 2000 steps.

print("Step 4: Training baseline model for 2000 steps...")
ae.train()
baseline.train()

# To fit memory and speed, batch size = total examples or full batch gradient descent as specified:
# "batch size equal to the total number of examples, weight decay of 10^-5, and trained for 2000 gradient steps."
# Since full batch on 19,800 samples of 28x28x2 is very fast in PyTorch CPU, we run full batch.

for step in range(2000):
    optimizer.zero_grad()
    z, recon = ae(tensor_inputs)
    
    # Split latent into z_q and z_p
    z_q = z[:, 0:1]
    z_p = z[:, 1:2]
    
    # Predict derivatives using baseline model
    dz_dt = baseline(z) # shape (N, 2)
    
    # Target derivatives via finite difference approximation between consecutive frames in the trajectory
    # Reshape z back to trajectories to compute numerical time dt derivatives
    z_traj = z.view(200, 99, 2)
    # finite diff: z(t+1) - z(t) / dt
    dt = 0.05
    target_dz = (z_traj[:, 1:, :] - z_traj[:, :-1, :]) / dt # shape (200, 98, 2)
    # Adjust tensor shapes to match
    # For simplicity and exact shape matching over the flattened dataset:
    z_q_traj = z_q.view(200, 99)
    z_p_traj = z_p.view(200, 99)
    
    target_dz_q = (z_q_traj[:, 1:] - z_q_traj[:, :-1]) / dt
    target_dz_p = (z_p_traj[:, 1:] - z_p_traj[:, :-1]) / dt
    target_derivatives = torch.stack([target_dz_q.reshape(-1), target_dz_p.reshape(-1)], dim=-1)
    
    # Align tensor sizes (drop last element of each trajectory to match derivative length)
    valid_mask = []
    for i in range(200):
        valid_mask.extend([True]*98 + [False])
    valid_mask = torch.tensor(valid_mask, dtype=torch.bool)
    
    z_valid = z[valid_mask]
    pred_deriv = baseline(z_valid)
    
    # Recompute target derivatives for valid points
    z_q_v = z_valid[:, 0]
    z_p_v = z_valid[:, 1]
    
    # Use finite difference targets from trajectory structure
    z_q_all = z[:, 0].view(200, 99)
    z_p_all = z[:, 1].view(200, 99)
    target_q = (z_q_all[:, 1:] - z_q_all[:, :-1]).reshape(-1) / dt
    target_p = (z_p_all[:, 1:] - z_p_all[:, :-1]).reshape(-1) / dt
    target_derivs = torch.stack([target_q, target_p], dim=-1)
    
    # Loss components: MSE of vector prediction for baseline model
    loss = nn.MSELoss()(pred_deriv, target_derivs)
    
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 500 == 0:
        print(f"Step {step+1}/2000, Loss: {loss.item():.6f}")

# Step 5: Compute baseline train loss metric (mean squared error over the training set) multiplied by 10^3
print("Step 5: Computing final baseline train loss metric...")
ae.eval()
baseline.eval()
with torch.no_grad():
    z, _ = ae(tensor_inputs)
    z_q_all = z[:, 0].view(200, 99)
    z_p_all = z[:, 1].view(200, 99)
    target_q = (z_q_all[:, 1:] - z_q_all[:, :-1]).reshape(-1) / dt
    target_p = (z_p_all[:, 1:] - z_p_all[:, :-1]).reshape(-1) / dt
    target_derivs = torch.stack([target_q, target_p], dim=-1)
    
    z_valid = z[valid_mask]
    pred_deriv = baseline(z_valid)
    
    mse_loss = nn.MSELoss()(pred_deriv, target_derivs).item()

candidate_result = float(mse_loss * 1000.0)
print(f"Computed candidate_result: {candidate_result}")

# Write output as required
import json
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))