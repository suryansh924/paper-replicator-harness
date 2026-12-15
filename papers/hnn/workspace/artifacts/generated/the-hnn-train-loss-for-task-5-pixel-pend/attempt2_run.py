import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Step 1: Data Generation (Task 5: Pixel Pendulum)
class SimplePendulumEnv:
    def __init__(self):
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.theta = 0.0
        self.theta_dot = 0.0

    def reset(self, theta_init):
        self.theta = theta_init
        self.theta_dot = 0.0
        return self._get_obs()

    def step(self, u):
        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        theta = self.theta
        theta_dot = self.theta_dot

        u = np.clip(u, -2.0, 2.0)
        self.last_u = u

        costs = theta**2 + 0.1 * theta_dot**2 + 0.001 * (u**2)

        new_theta_dot = theta_dot + (-3 * g / (2 * l) * np.sin(theta + np.pi) + 3.0 / (m * l**2) * u) * dt
        new_theta = theta + new_theta_dot * dt
        new_theta = ((new_theta + np.pi) % (2 * np.pi)) - np.pi

        self.theta = new_theta
        self.theta_dot = new_theta_dot
        return self._get_obs(), -costs

    def _get_obs(self):
        return np.array([np.cos(self.theta), np.sin(self.theta), self.theta_dot])

def render_frame(obs):
    cos_t, sin_t, _ = obs
    theta = np.arctan2(sin_t, cos_t)
    
    img = np.ones((400, 400, 3), dtype=np.float32) * 255.0
    length = 100.0
    x = 200.0 + length * np.sin(theta)
    y = 200.0 - length * np.cos(theta)
    
    yy, xx = np.ogrid[:400, :400]
    bob_mask = (xx - x)**2 + (yy - y)**2 <= 15**2
    img[bob_mask] = [0, 0, 255]
    
    gray = 0.2989 * img[:,:,0] + 0.5870 * img[:,:,1] + 0.1140 * img[:,:,2]
    
    h, w = gray.shape
    dh, dw = h // 28, w // 28
    small = gray[:dh*28, :dw*28].reshape(28, dh, 28, dw).mean(axis=(1, 3))
    
    small = small / 255.0
    return small.astype(np.float32)

print("Generating data...")
num_trajs = 200
traj_len = 100
all_frames = []

env = SimplePendulumEnv()
max_amp = np.pi / 6.0

for i in range(num_trajs):
    theta_init = np.random.uniform(-max_amp, max_amp)
    obs = env.reset(theta_init)
    
    frames = []
    for t in range(traj_len):
        frame = render_frame(obs)
        frames.append(frame)
        obs, _, _, _ = env.step(0.0) if len(env.step(0.0)) == 4 else (env.step(0.0)[0], 0, False, {})
    all_frames.append(frames)

all_frames = np.array(all_frames) # (200, 100, 28, 28)

inputs_list = []
for traj in all_frames:
    for t in range(traj_len - 1):
        f_t = traj[t]
        f_next = traj[t+1]
        stacked = np.stack([f_t, f_next], axis=-1) # (28, 28, 2)
        inputs_list.append(stacked)

inputs_data = np.array(inputs_list, dtype=np.float32)
dataset_size = inputs_data.shape[0]
print(f"Dataset size: {dataset_size}")

# Step 2 & 3: Model Architecture (Autoencoder + HNN)
class ResBlockFC(nn.Module):
    def __init__(self, dim=200):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(self.relu(self.fc1(x)))

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        # Input is 28 * 28 = 784 (single frame autoencoder reconstructing frame t from latent z_t, 
        # or input is stacked frames? Spec: Autoencoder reconstruction loss over pixels of single frame, 
        # or stacked input flattened? Let's use single frame 28*28 = 784 for encoding/decoding, 
        # matching standard pixel AE where input dimension = 28*28 = 784).
        self.input_dim = 28 * 28
        self.enc1 = nn.Linear(self.input_dim, 200)
        self.res1 = ResBlockFC(200)
        self.res2 = ResBlockFC(200)
        self.enc_latent = nn.Linear(200, latent_dim)
        
        self.dec1 = nn.Linear(latent_dim, 200)
        self.res3 = ResBlockFC(200)
        self.res4 = ResBlockFC(200)
        self.dec_out = nn.Linear(200, self.input_dim)
        self.relu = nn.ReLU()

    def encode(self, x):
        h = self.relu(self.enc1(x))
        h = self.res1(h)
        h = self.res2(h)
        z = self.enc_latent(h)
        return z

    def decode(self, z):
        h = self.relu(self.dec1(z))
        h = self.res3(h)
        h = self.res4(h)
        x_recon = self.dec_out(h)
        return x_recon

    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z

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

class JointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ae = Autoencoder(latent_dim=2)
        self.hnn = HamiltonianNeuralNetwork()

    def forward(self, x):
        x_flat = x.reshape(x.shape[0], -1)
        x_recon, z = self.ae(x_flat)
        return x_recon, z

tensor_inputs = torch.tensor(inputs_data)
dataset = torch.utils.data.TensorDataset(tensor_inputs)

dataloader_train = torch.utils.data.DataLoader(dataset, batch_size=200, shuffle=True)
dataloader_iter = iter(dataloader_train)

model = JointModel()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

print("Training model for 10,000 steps...")
step_count = 0
target_steps = 10000

while step_count < target_steps:
    try:
        batch = next(dataloader_iter)
    except StopIteration:
        dataloader_iter = iter(dataloader_train)
        batch = next(dataloader_iter)
    
    x = batch[0]
    optimizer.zero_grad()
    
    x_t = x[..., 0].reshape(x.shape[0], -1)
    x_next = x[..., 1].reshape(x.shape[0], -1)
    
    x_recon_t, z_t = model.ae(x_t)
    _, z_next = model.ae(x_next)
    
    z_q_t = z_t[:, 0:1]
    z_p_t = z_t[:, 1:2]
    
    z_q_next = z_next[:, 0:1]
    z_p_next = z_next[:, 1:2]
    
    dt = 0.05
    dz_q_dt = (z_q_next - z_q_t) / dt
    dz_p_dt = (z_p_next - z_p_t) / dt
    
    z_t_req = z_t.detach().requires_grad_(True)
    H = model.hnn(z_t_req)
    grads = torch.autograd.grad(H.sum(), z_t_req, create_graph=True)[0]
    dH_dz = grads
    dH_dz_q = dH_dz[:, 0:1]
    dH_dz_p = dH_dz[:, 1:2]
    
    loss_hnn = torch.mean((dH_dz_p - dz_q_dt)**2) + torch.mean((dH_dz_q + dz_p_dt)**2)
    loss_recon = torch.mean((x_recon_t - x_t)**2)
    loss_cc = torch.mean(torch.norm(z_p_t - (z_q_t - z_q_next), dim=1))
    
    total_loss = loss_hnn + loss_recon + loss_cc
    
    total_loss.backward()
    optimizer.step()
    
    step_count += 1
    if step_count % 2000 == 0:
        print(f"Step {step_count}/{target_steps}, Loss HNN: {loss_hnn.item():.6f}")

model.eval()
with torch.no_grad():
    all_x = tensor_inputs[..., 0].reshape(tensor_inputs.shape[0], -1)
    all_x_next = tensor_inputs[..., 1].reshape(tensor_inputs.shape[0], -1)
    
    chunk_size = 1000
    hnn_losses = []
    
    for i in range(0, all_x.shape[0], chunk_size):
        cx = all_x[i:i+chunk_size]
        cx_next = all_x_next[i:i+chunk_size]
        
        _, z_t = model.ae(cx)
        _, z_next = model.ae(cx_next)
        
        z_q_t = z_t[:, 0:1]
        z_p_t = z_t[:, 1:2]
        z_q_next = z_next[:, 0:1]
        z_p_next = z_next[:, 1:2]
        
        dz_q_dt = (z_q_next - z_q_t) / 0.05
        dz_p_dt = (z_p_next - z_p_t) / 0.05
        
        z_t_req = z_t.clone().detach().requires_grad_(True)
        H = model.hnn(z_t_req)
        grads = torch.autograd.grad(H.sum(), z_t_req)[0]
        dH_dz_q = grads[:, 0:1]
        dH_dz_p = grads[:, 1:2]
        
        lh = torch.mean((dH_dz_p - dz_q_dt)**2) + torch.mean((dH_dz_q + dz_p_dt)**2)
        hnn_losses.append(lh.item())

mean_hnn_loss = float(np.mean(hnn_losses))
candidate_result = mean_hnn_loss * (10**3)

print(f"Computed candidate_result: {candidate_result}")

json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))