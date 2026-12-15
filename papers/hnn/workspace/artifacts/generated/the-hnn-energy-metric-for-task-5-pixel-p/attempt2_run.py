import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Ensure reproducibility as much as possible
np.random.seed(42)
torch.manual_seed(42)

# --- STEP 1: Data Pipeline ---
class SyntheticPixelPendulumDataset:
    def __init__(self, num_trajectories=200, frames_per_traj=100):
        self.num_trajectories = num_trajectories
        self.frames_per_traj = frames_per_traj
        self.dt = 0.05
        
    def generate(self):
        g = 9.81
        l = 1.0
        
        all_inputs = []
        all_targets_dzdt = []
        all_targets_dpdt = []
        all_raw_states = []
        
        for _ in range(self.num_trajectories):
            theta0 = np.random.uniform(-np.pi/6, np.pi/6)
            omega0 = np.random.uniform(-0.1, 0.1)
            
            theta = theta0
            omega = omega0
            
            traj_states = []
            for _ in range(self.frames_per_traj):
                traj_states.append((theta, omega))
                dtheta = omega
                domega = -3.0 * g / (2.0 * l) * np.sin(theta)
                theta += dtheta * self.dt
                omega += domega * self.dt
                theta = np.clip(theta, -np.pi/6, np.pi/6)
                
            traj_states = np.array(traj_states)
            all_raw_states.append(traj_states)
            
        dataset_inputs = []
        dataset_dzdt = []
        dataset_dpdt = []
        
        for traj in all_raw_states:
            frames = []
            for theta, omega in traj:
                img = np.zeros((28, 28), dtype=np.float32)
                cx, cy = 14, 14
                length = 10
                x = int(cx + length * np.sin(theta))
                y = int(cy - length * np.cos(theta))
                x = np.clip(x, 0, 27)
                y = np.clip(y, 0, 27)
                img[y, x] = 1.0
                frames.append(img)
                
            frames = np.array(frames)
            
            for t in range(self.frames_per_traj - 1):
                pair = np.stack([frames[t], frames[t+1]], axis=-1)
                dataset_inputs.append(pair)
                
                dt = self.dt
                theta_t, omega_t = traj[t]
                theta_next, omega_next = traj[t+1]
                dzq_dt = (theta_next - theta_t) / dt
                dp_dt = (omega_next - omega_t) / dt
                
                dataset_dzdt.append(dzq_dt)
                dataset_dpdt.append(dp_dt)
                
        dataset_inputs = np.array(dataset_inputs, dtype=np.float32)
        dataset_dzdt = np.array(dataset_dzdt, dtype=np.float32)
        dataset_dpdt = np.array(dataset_dpdt, dtype=np.float32)
        
        return torch.tensor(dataset_inputs), torch.tensor(dataset_dzdt), torch.tensor(dataset_dpdt), all_raw_states

print("Generating dataset...")
data_gen = SyntheticPixelPendulumDataset(num_trajectories=200, frames_per_traj=100)
inputs, target_dzq, target_dp, raw_states = data_gen.generate()
inputs_cf = inputs.permute(0, 3, 1, 2)

# --- STEP 2: Autoencoder & Auxiliary Loss ---
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.relu = nn.ReLU()
        
    def forward(self, x):
        return self.relu(x + self.fc(x))

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 28 * 28 * 2
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.input_dim, 200),
            nn.ReLU(),
            ResidualBlock(200),
            ResidualBlock(200),
            ResidualBlock(200),
            nn.Linear(200, 2)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 200),
            nn.ReLU(),
            ResidualBlock(200),
            ResidualBlock(200),
            ResidualBlock(200),
            nn.Linear(200, self.input_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        x_recon = x_recon.view(-1, 2, 28, 28)
        return z, x_recon

# --- STEP 3: HNN Component ---
class HamiltonianNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 1)
        )
        
    def forward(self, z):
        return self.net(z)

class HNNModel(nn.Module):
    def __init__(self, ae, hnn):
        super().__init__()
        self.ae = ae
        self.hnn = hnn
        
    def forward(self, x):
        z, x_recon = self.ae(x)
        z_q = z[:, 0:1]
        z_p = z[:, 1:2]
        
        z_grad = z.clone().detach().requires_grad_(True)
        H = self.hnn(z_grad)
        grads = torch.autograd.grad(H.sum(), z_grad, create_graph=True)[0]
        dH_dzq = grads[:, 0:1]
        dH_dzp = grads[:, 1:2]
        
        return z, x_recon, dH_dzp, dH_dzq

# --- STEP 4: Joint Training Loop ---
ae = Autoencoder()
hnn = HamiltonianNeuralNetwork()
model = HNNModel(ae, hnn)

optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

print("Training HNN + Autoencoder...")
batch_size = 200
dataset_size = inputs_cf.shape[0]

model.train()
iterations = 10000  # Full 10,000 gradient steps as specified in the spec
for step in range(iterations):
    indices = torch.randperm(dataset_size)[:batch_size]
    batch_x = inputs_cf[indices]
    batch_dzq = target_dzq[indices].unsqueeze(1)
    batch_dp = target_dp[indices].unsqueeze(1)
    
    optimizer.zero_grad()
    z, x_recon, dH_dzp, dH_dzq = model(batch_x)
    
    z_q = z[:, 0:1]
    z_p = z[:, 1:2]
    
    loss_hnn = torch.mean((dH_dzp - batch_dzq)**2) + torch.mean((dH_dzq + batch_dp)**2)
    loss_ae = torch.mean((x_recon - batch_x)**2)
    loss_cc = torch.mean((z_p - (-batch_dzq))**2)
    
    loss = loss_hnn + loss_ae + loss_cc
    loss.backward()
    optimizer.step()

# --- STEP 5: Evaluation and Energy Metric Computation ---
model.eval()
print("Evaluating and computing energy metric...")

def latent_ode(t, z_flat):
    z_tensor = torch.tensor(z_flat, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    H = hnn(z_tensor)
    grads = torch.autograd.grad(H.sum(), z_tensor)[0].detach().numpy()[0]
    dzq_dt = grads[1]
    dzp_dt = -grads[0]
    return [dzq_dt, dzp_dt]

z_test_init = np.random.uniform(-0.1, 0.1, size=2)
t_span = (0, 5.0)
t_eval = np.linspace(0, 5.0, 100)

sol = solve_ivp(latent_ode, t_span, z_test_init, t_eval=t_eval, rtol=1e-9, atol=1e-9)
z_pred_traj = sol.y.T

z_pred_tensor = torch.tensor(z_pred_traj, dtype=torch.float32)
with torch.no_grad():
    recon_pixels = ae.decoder(z_pred_tensor).view(-1, 2, 28, 28)

gt_traj_states = raw_states[0][:100]
gt_pixels = []
for theta, omega in gt_traj_states:
    img = np.zeros((28, 28), dtype=np.float32)
    cx, cy = 14, 14
    length = 10
    x = int(cx + length * np.sin(theta))
    y = int(cy - length * np.cos(theta))
    x = np.clip(x, 0, 27)
    y = np.clip(y, 0, 27)
    img[y, x] = 1.0
    gt_pixels.append(img)
gt_pixels = np.array(gt_pixels)

gt_pairs = []
for t in range(len(gt_pixels) - 1):
    gt_pairs.append(np.stack([gt_pixels[t], gt_pixels[t+1]], axis=0))
gt_pairs = torch.tensor(np.array(gt_pairs), dtype=torch.float32)

pred_pairs = recon_pixels[:99]

mse_val = torch.mean((pred_pairs - gt_pairs)**2).item()
candidate_result = float(mse_val * 1e3)

print(f"Computed candidate_result: {candidate_result}")

os.makedirs(".", exist_ok=True)
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))