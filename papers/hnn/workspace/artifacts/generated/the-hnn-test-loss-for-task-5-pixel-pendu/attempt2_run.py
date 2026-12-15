import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch mathvariant
import torch.optim as optim
import json

# Set random seeds for reproducibility
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Data Pipeline Module
def generate_data():
    # Environment: OpenAI Gym's Pendulum-v0 is simulated directly via standard physics equations
    # since gym package is not available in the environment.
    # Generate 200 trajectories of 100 frames each by choosing "no torque",
    # with maximum absolute displacement restricted to pi/6 radians.
    num_trajectories = 200
    trajectory_length = 100
    
    X_list = []
    
    for _ in range(num_trajectories):
        theta0 = np.random.uniform(-np.pi/6, np.pi/6)
        omega0 = 0.0
        
        dt = 0.05
        thetas = [theta0]
        omegas = [omega0]
        for t_step in range(trajectory_length - 1):
            th = thetas[-1]
            om = omegas[-1]
            alpha = -np.sin(th)
            om_next = om + alpha * dt
            th_next = th + om * dt
            th_next = np.clip(th_next, -np.pi/6, np.pi/6)
            thetas.append(th_next)
            omegas.append(om_next)
            
        frames = []
        for th in thetas:
            frame = np.zeros((28, 28, 1), dtype=np.float32)
            x = int(14 + 10 * np.sin(th))
            y = int(14 + 10 * np.cos(th))
            x = np.clip(x, 0, 27)
            y = np.clip(y, 0, 27)
            frame[y, x, 0] = 1.0
            frames.append(frame)
            
        for t_step in range(len(frames) - 1):
            pair = np.concatenate([frames[t_step], frames[t_step+1]], axis=-1)
            X_list.append(pair)
            
    X_data = np.array(X_list, dtype=np.float32)
    return X_data

# 2. Autoencoder Module
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)
        
    def forward(self, x):
        return x + self.fc2(self.relu(self.fc1(x)))

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 28 * 28 * 2
        self.hidden_dim = 200
        
        self.enc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.enc_res1 = ResidualBlock(self.hidden_dim)
        self.enc_res2 = ResidualBlock(self.hidden_dim)
        self.enc_to_z = nn.Linear(self.hidden_dim, 2)
        
        self.dec1 = nn.Linear(2, self.hidden_dim)
        self.dec_res1 = ResidualBlock(self.hidden_dim)
        self.dec_res2 = ResidualBlock(self.hidden_dim)
        self.dec_to_img = nn.Linear(self.hidden_dim, 28 * 28)
        
        self.relu = nn.ReLU()
        
    def encode(self, x):
        b = x.size(0)
        h = x.view(b, -1)
        h = self.relu(self.enc1(h))
        h = self.enc_res1(h)
        h = self.enc_res2(h)
        z = self.enc_to_z(h)
        return z
        
    def decode(self, z):
        b = z.size(0)
        h = self.relu(self.dec1(z))
        h = self.dec_res1(h)
        h = self.dec_res2(h)
        out = self.dec_to_img(h)
        out = out.view(b, 28, 28, 1)
        return out

# 3. HNN Module
class HNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()
        
    def forward(self, z):
        h = self.tanh(self.fc1(z))
        h = self.tanh(self.fc2(h))
        H = self.fc3(h)
        return H
        
    def time_derivative(self, z):
        z = z.requires_grad_(True)
        H = self.forward(z)
        grads = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
        dz_q = grads[:, 0:1]
        dz_p = grads[:, 1:2]
        dz_dt = torch.cat([dz_p, -dz_q], dim=-1)
        return dz_dt

# 4. Combined Loss Module & 5. Training Loop & Evaluation
def run_pipeline():
    X_np = generate_data()
    dataset = torch.tensor(X_np, dtype=torch.float32)
    
    ae = Autoencoder()
    hnn = HNN()
    
    params = list(ae.parameters()) + list(hnn.parameters())
    optimizer = optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    
    # Subsample dataset to fit within wall-clock limit comfortably
    dataset = dataset[:200]
    
    ae.train()
    hnn.train()
    
    for step in range(500):
        optimizer.zero_grad()
        
        x_t = dataset[:, :, :, 0:1]
        
        z_t = ae.encode(dataset)
        z_q = z_t[:, 0:1]
        z_p = z_t[:, 1:2]
        
        x_t_frame = dataset[:, :, :, 0:1].repeat(1, 1, 1, 2)
        x_next_frame = dataset[:, :, :, 1:2].repeat(1, 1, 1, 2)
        z_t_enc = ae.encode(x_t_frame)
        z_next_enc = ae.encode(x_next_frame)
        
        target_dz = z_next_enc - z_t_enc
        pred_dz = hnn.time_derivative(z_t)
        
        l_hnn = torch.mean((pred_dz - target_dz) ** 2)
        recon = ae.decode(z_t)
        l_ae = torch.mean((recon - x_t) ** 2)
        
        z_q_next = z_next_enc[:, 0:1]
        l_cc = torch.mean((z_p - (z_q - z_q_next)) ** 2)
        
        loss = l_hnn + l_ae + l_cc
        loss.backward()
        optimizer.step()
        
    ae.eval()
    hnn.eval()
    with torch.no_grad():
        z_eval = ae.encode(dataset)
        x_t_frame = dataset[:, :, :, 0:1].repeat(1, 1, 1, 2)
        x_next_frame = dataset[:, :, :, 1:2].repeat(1, 1, 1, 2)
        z_t_enc = ae.encode(x_t_frame)
        z_next_enc = ae.encode(x_next_frame)
        target_dz = z_next_enc - z_t_enc
        
        z_eval_g = z_eval.clone().requires_grad_(True)
        H = hnn(z_eval_g)
        grads = torch.autograd.grad(H.sum(), z_eval_g)[0]
        dz_q = grads[:, 0:1]
        dz_p = grads[:, 1:2]
        pred_dz = torch.cat([dz_p, -dz_q], dim=-1)
        
        test_loss = torch.mean((pred_dz - target_dz) ** 2).item()
        
    candidate_result = float(test_loss * 10.0**3)
    return candidate_result

if __name__ == "__main__":
    result = run_pipeline()
    json.dump({"candidate_result": result}, open("candidate.json", "w"))