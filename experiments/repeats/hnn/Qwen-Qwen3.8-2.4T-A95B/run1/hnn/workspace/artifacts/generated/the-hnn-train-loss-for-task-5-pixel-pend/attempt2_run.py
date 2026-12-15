import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from scipy.ndimage import zoom

# ============================================================
# Step 1: Generate data (Pixel Pendulum)
# ============================================================
np.random.seed(42)
torch.manual_seed(42)

g = 9.8
l = 1.0
dt_env = 0.05
num_traj = 200
num_frames = 100
max_theta = np.pi / 6.0

def pendulum_dynamics(t, state):
    theta, omega = state
    dtheta = omega
    domega = -3.0 * g / (2.0 * l) * np.sin(theta)
    return [dtheta, domega]

def render_pendulum(theta, size=400):
    """Render pendulum as a simple image (white arm on black background)."""
    img = np.zeros((size, size), dtype=np.float64)
    cx, cy = size // 2, size // 2
    arm_len = size * 0.35
    end_x = cx + arm_len * np.sin(theta)
    end_y = cy + arm_len * np.cos(theta)
    # Draw arm as a line using vectorized approach
    num_pts = 200
    ts = np.linspace(0, 1, num_pts)
    xs = (cx + ts * (end_x - cx)).astype(int)
    ys = (cy + ts * (end_y - cy)).astype(int)
    # Clip to valid range
    valid = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
    xs, ys = xs[valid], ys[valid]
    img[ys, xs] = 255.0
    # Thicken line
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            nxs = np.clip(xs + dx, 0, size - 1)
            nys = np.clip(ys + dy, 0, size - 1)
            img[nys, nxs] = 255.0
    # Draw bob
    ex, ey = int(end_x), int(end_y)
    bob_r = 10
    yy, xx = np.ogrid[-bob_r:bob_r+1, -bob_r:bob_r+1]
    mask = xx*xx + yy*yy <= bob_r*bob_r
    by = np.clip(ey + yy[mask], 0, size-1)
    bx = np.clip(ex + xx[mask], 0, size-1)
    img[by, bx] = 255.0
    return img

trajectories_thetas = []
attempts = 0
while len(trajectories_thetas) < num_traj and attempts < 10000:
    attempts += 1
    theta0 = np.random.uniform(-max_theta * 0.9, max_theta * 0.9)
    omega0 = np.random.uniform(-1.5, 1.5)
    
    t_eval = np.linspace(0, dt_env * (num_frames - 1), num_frames)
    sol = solve_ivp(pendulum_dynamics, [0, dt_env * (num_frames - 1)], [theta0, omega0],
                    method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-12)
    
    if sol.status != 0:
        continue
    
    thetas = sol.y[0]
    if np.max(np.abs(thetas)) > max_theta:
        continue
    
    trajectories_thetas.append(thetas)

print(f"Generated {len(trajectories_thetas)} trajectories in {attempts} attempts")

# ============================================================
# Step 2: Preprocess frames
# ============================================================
# Render and preprocess all frames
# To save memory, render grayscale directly and downsample
all_samples = []  # list of arrays per trajectory, shape (99, 28, 28, 2)

for traj_idx, thetas in enumerate(trajectories_thetas):
    traj_frames = []
    for i in range(num_frames):
        gray = render_pendulum(thetas[i])  # 400x400 grayscale
        # Downsample to 28x28
        scale = 28.0 / 400.0
        small = zoom(gray, scale, order=1)
        small = small[:28, :28]
        if small.shape != (28, 28):
            small = np.pad(small, ((0, 28-small.shape[0]), (0, 28-small.shape[1])))[:28, :28]
        traj_frames.append(small / 255.0)
    
    traj_samples = []
    for i in range(num_frames - 1):
        sample = np.stack([traj_frames[i], traj_frames[i+1]], axis=-1)  # 28x28x2
        traj_samples.append(sample)
    all_samples.append(np.array(traj_samples, dtype=np.float32))  # (99, 28, 28, 2)

# ============================================================
# Step 3: Split data (80/20 over trajectories)
# ============================================================
num_train_traj = 160
indices = np.random.permutation(num_traj)
train_indices = indices[:num_train_traj]
test_indices = indices[num_train_traj:]

train_data = np.concatenate([all_samples[i] for i in train_indices], axis=0)
test_data = np.concatenate([all_samples[i] for i in test_indices], axis=0)

print(f"Train samples: {train_data.shape[0]}, Test samples: {test_data.shape[0]}")

# Flatten for FC network: 28*28*2 = 1568
train_flat = train_data.reshape(-1, 1568).astype(np.float32)

# Target for decoder: first frame only (28*28*1 = 784)
train_target = train_data[:, :, :, 0].reshape(-1, 784).astype(np.float32)

# Separate frames for HNN
train_frame1 = train_data[:, :, :, 0].reshape(-1, 784).astype(np.float32)
train_frame2 = train_data[:, :, :, 1].reshape(-1, 784).astype(np.float32)

# Free memory
del all_samples, train_data, test_data

# ============================================================
# Step 4: Build the Autoencoder
# ============================================================
class ResidualEncoder(nn.Module):
    def __init__(self, input_dim=1568, hidden_dim=200, latent_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1)) + h1
        h3 = F.relu(self.fc3(h2)) + h2
        z = self.fc4(h3)
        return z

class ResidualDecoder(nn.Module):
    def __init__(self, latent_dim=2, hidden_dim=200, output_dim=784):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, z):
        h1 = F.relu(self.fc1(z))
        h2 = F.relu(self.fc2(h1)) + h1
        h3 = F.relu(self.fc3(h2)) + h2
        out = self.fc4(h3)
        return out

# ============================================================
# Step 5: Build the HNN module
# ============================================================
class HNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=200):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, z):
        h = torch.tanh(self.fc1(z))
        h = torch.tanh(self.fc2(h))
        H = self.fc3(h)
        return H.squeeze(-1)
    
    def symplectic_gradient(self, z):
        z_in = z.detach().requires_grad_(True)
        H = self.forward(z_in)
        dH = torch.autograd.grad(H.sum(), z_in, create_graph=True)[0]
        dH_dq = dH[:, 0]
        dH_dp = dH[:, 1]
        return dH_dp, -dH_dq

# ============================================================
# Step 6: Compute time-derivative targets (done during training via finite diff)
# ============================================================

# ============================================================
# Step 7: Implement the combined loss
# ============================================================
encoder = ResidualEncoder()
decoder = ResidualDecoder()
hnn = HNN()

all_params = list(encoder.parameters()) + list(decoder.parameters()) + list(hnn.parameters())

# ============================================================
# Step 8: Train the model
# ============================================================
optimizer = torch.optim.Adam(all_params, lr=1e-3, weight_decay=1e-5)

train_input_t = torch.tensor(train_flat)
train_target_t = torch.tensor(train_target)
train_f1_t = torch.tensor(train_frame1)
train_f2_t = torch.tensor(train_frame2)

del train_flat, train_target, train_frame1, train_frame2

batch_size = 200
num_steps = 10000
n_samples = train_input_t.shape[0]

print(f"Training for {num_steps} steps, {n_samples} samples, batch_size={batch_size}")

for step in range(num_steps):
    optimizer.zero_grad()
    
    idx = np.random.choice(n_samples, size=batch_size, replace=False)
    
    x_batch = train_input_t[idx]
    target_batch = train_target_t[idx]
    f1_batch = train_f1_t[idx]
    f2_batch = train_f2_t[idx]
    
    # Autoencoder loss
    z = encoder(x_batch)
    recon = decoder(z)
    ae_loss = F.mse_loss(recon, target_batch)
    
    # HNN loss
    z_t = encoder(f1_batch)
    z_tp1 = encoder(f2_batch)
    
    dz_dt = z_tp1 - z_t
    dzq_dt = dz_dt[:, 0]
    dzp_dt = dz_dt[:, 1]
    
    dH_dp, neg_dH_dq = hnn.symplectic_gradient(z_t)
    
    hnn_loss = torch.mean((dH_dp - dzq_dt)**2 + (neg_dH_dq + dzp_dt)**2)
    
    # Canonical coordinate loss
    cc_loss = torch.mean((z_t[:, 1] - (z_t[:, 0] - z_tp1[:, 0]))**2)
    
    # Total loss
    total_loss = hnn_loss + ae_loss + cc_loss
    
    total_loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"Step {step+1}: total={total_loss.item():.6f}, hnn={hnn_loss.item():.6f}, ae={ae_loss.item():.6f}, cc={cc_loss.item():.6f}")

# ============================================================
# Step 9: Evaluate and extract the scalar
# ============================================================
encoder.eval()
hnn.eval()

# Compute HNN loss on full training set in chunks to save memory
chunk_size = 4000
total_hnn_loss = 0.0
total_count = 0

with torch.no_grad():
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        f1_chunk = train_f1_t[start:end]
        f2_chunk = train_f2_t[start:end]
        
        z_t_chunk = encoder(f1_chunk)
        z_tp1_chunk = encoder(f2_chunk)
        
        dz_dt_chunk = z_tp1_chunk - z_t_chunk
        dzq_dt_chunk = dz_dt_chunk[:, 0]
        dzp_dt_chunk = dz_dt_chunk[:, 1]
        
        # Need grad for symplectic gradient
        z_t_grad = z_t_chunk.detach().requires_grad_(True)
        H_vals = hnn(z_t_grad)
        dH = torch.autograd.grad(H_vals.sum(), z_t_grad, create_graph=False)[0]
        dH_dq = dH[:, 0].detach()
        dH_dp = dH[:, 1].detach()
        
        pred_dzq = dH_dp
        pred_dzp = -dH_dq
        
        chunk_loss = torch.sum((pred_dzq - dzq_dt_chunk)**2 + (pred_dzp + dzp_dt_chunk)**2).item()
        total_hnn_loss += chunk_loss
        total_count += (end - start)

hnn_train_loss = total_hnn_loss / total_count
candidate_result = hnn_train_loss * 1e3

print(f"\nHNN Train Loss: {hnn_train_loss:.8f}")
print(f"HNN Train Loss x 10^3: {candidate_result:.6f}")

import json
json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))