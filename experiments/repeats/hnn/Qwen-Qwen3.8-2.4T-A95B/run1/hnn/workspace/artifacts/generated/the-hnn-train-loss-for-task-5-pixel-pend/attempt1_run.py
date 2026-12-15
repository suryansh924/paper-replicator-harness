import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from scipy.ndimage import zoom

# ============================================================
# Step 1: Generate data (Pixel Pendulum)
# ============================================================
# Since we cannot use OpenAI Gym (not in allowed packages), we simulate
# the pendulum dynamics directly and render frames ourselves.
# Pendulum-v0: theta'' = -3g/(2l)*sin(theta) + 3/(m*l^2)*torque
# With torque=0: theta'' = -3g/(2l)*sin(theta)
# g=9.8, l=1.0, m=1.0 => theta'' = -14.7*sin(theta)
# dt for Pendulum-v0 is 0.05s

np.random.seed(42)
torch.manual_seed(42)

g = 9.8
l = 1.0
m = 1.0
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
    img = np.zeros((size, size, 3), dtype=np.float64)
    cx, cy = size // 2, size // 2
    arm_len = size * 0.35
    # Pendulum hangs down, theta measured from downward vertical
    # In gym rendering, the arm goes from center
    end_x = int(cx + arm_len * np.sin(theta))
    end_y = int(cy + arm_len * np.cos(theta))
    # Draw arm as a line
    num_pts = 100
    for i in range(num_pts + 1):
        t = i / num_pts
        px = int(cx + t * (end_x - cx))
        py = int(cy + t * (end_y - cy))
        if 0 <= px < size and 0 <= py < size:
            img[py, px, :] = 255.0
            # Make line thicker
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    npx, npy = px + dx, py + dy
                    if 0 <= npx < size and 0 <= npy < size:
                        img[npy, npx, :] = 255.0
    # Draw bob at end
    bob_r = 8
    for dx in range(-bob_r, bob_r + 1):
        for dy in range(-bob_r, bob_r + 1):
            if dx*dx + dy*dy <= bob_r*bob_r:
                px, py = end_x + dx, end_y + dy
                if 0 <= px < size and 0 <= py < size:
                    img[py, px, :] = 255.0
    return img

trajectories = []
attempts = 0
while len(trajectories) < num_traj and attempts < 5000:
    attempts += 1
    # Sample initial conditions with |theta| <= pi/6
    theta0 = np.random.uniform(-max_theta, max_theta)
    omega0 = np.random.uniform(-2.0, 2.0)
    
    sol = solve_ivp(pendulum_dynamics, [0, dt_env * num_frames], [theta0, omega0],
                    method='RK45', t_eval=np.linspace(0, dt_env * num_frames, num_frames),
                    rtol=1e-9, atol=1e-12)
    
    if sol.status != 0:
        continue
    
    thetas = sol.y[0]
    if np.max(np.abs(thetas)) > max_theta:
        continue
    
    # Render frames
    frames = []
    for i in range(num_frames):
        img = render_pendulum(thetas[i])
        frames.append(img)
    trajectories.append(np.array(frames))

print(f"Generated {len(trajectories)} trajectories in {attempts} attempts")

# ============================================================
# Step 2: Preprocess frames
# ============================================================
def preprocess_frame(frame):
    """Crop, desaturate, downsample to 28x28x1."""
    # Center crop to square (already square 400x400)
    # Desaturate: luminance-weighted grayscale
    gray = 0.2989 * frame[:, :, 0] + 0.5870 * frame[:, :, 1] + 0.1140 * frame[:, :, 2]
    # Downsample to 28x28 using bilinear (via scipy zoom)
    scale = 28.0 / 400.0
    small = zoom(gray, scale, order=1)
    # Ensure exact 28x28
    small = small[:28, :28]
    if small.shape != (28, 28):
        small = np.resize(small, (28, 28))
    return small / 255.0  # Normalize to [0, 1]

# Build input samples: concatenate consecutive frames -> 28x28x2
all_samples = []  # list of arrays, one per trajectory
for traj in trajectories:
    traj_samples = []
    for i in range(num_frames - 1):
        f1 = preprocess_frame(traj[i])
        f2 = preprocess_frame(traj[i + 1])
        sample = np.stack([f1, f2], axis=-1)  # 28x28x2
        traj_samples.append(sample)
    all_samples.append(np.array(traj_samples))  # (99, 28, 28, 2)

# ============================================================
# Step 3: Split data (80/20 over trajectories)
# ============================================================
num_train_traj = 160
num_test_traj = 40
indices = np.random.permutation(num_traj)
train_indices = indices[:num_train_traj]
test_indices = indices[num_train_traj:]

train_data = np.concatenate([all_samples[i] for i in train_indices], axis=0)  # (160*99, 28, 28, 2)
test_data = np.concatenate([all_samples[i] for i in test_indices], axis=0)

print(f"Train samples: {train_data.shape[0]}, Test samples: {test_data.shape[0]}")

# Flatten for FC network: 28*28*2 = 1568
train_flat = train_data.reshape(-1, 1568).astype(np.float32)
test_flat = test_data.reshape(-1, 1568).astype(np.float32)

# Target for decoder: first frame only (28*28*1 = 784)
train_target = train_data[:, :, :, 0].reshape(-1, 784).astype(np.float32)
test_target = test_data[:, :, :, 0].reshape(-1, 784).astype(np.float32)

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
        h2 = F.relu(self.fc2(h1)) + h1  # residual
        h3 = F.relu(self.fc3(h2)) + h2  # residual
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
        h2 = F.relu(self.fc2(h1)) + h1  # residual
        h3 = F.relu(self.fc3(h2)) + h2  # residual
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
        z = z.requires_grad_(True)
        H = self.forward(z)
        dH = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
        dH_dq = dH[:, 0]
        dH_dp = dH[:, 1]
        # z_dot_q = dH/dp, z_dot_p = -dH/dq
        return dH_dp, -dH_dq

# ============================================================
# Step 6: Compute time-derivative targets
# ============================================================
# For each pair of consecutive frames, we have z_t and z_{t+1}
# dz/dt ≈ z_{t+1} - z_t (unit timestep)
# The input is already (frame_t, frame_{t+1}) concatenated
# We need to encode frame_t and frame_{t+1} separately

# Prepare separate frame data for encoding
train_frame1 = train_data[:, :, :, 0].reshape(-1, 784).astype(np.float32)
train_frame2 = train_data[:, :, :, 1].reshape(-1, 784).astype(np.float32)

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

batch_size = 200
num_steps = 10000
n_samples = train_flat.shape[0]

print(f"Training for {num_steps} steps, {n_samples} samples, batch_size={batch_size}")

for step in range(num_steps):
    optimizer.zero_grad()
    
    # Sample a batch
    idx = np.random.choice(n_samples, size=min(batch_size, n_samples), replace=False)
    
    x_batch = train_input_t[idx]  # (B, 1568)
    target_batch = train_target_t[idx]  # (B, 784)
    f1_batch = train_f1_t[idx]  # (B, 784)
    f2_batch = train_f2_t[idx]  # (B, 784)
    
    # Autoencoder: encode the concatenated input, decode to reconstruct first frame
    z = encoder(x_batch)  # (B, 2)
    recon = decoder(z)  # (B, 784)
    ae_loss = F.mse_loss(recon, target_batch)
    
    # HNN loss: encode frame1 and frame2 separately to get z_t and z_{t+1}
    z_t = encoder(f1_batch)  # (B, 2)
    z_tp1 = encoder(f2_batch)  # (B, 2)
    
    # Finite difference targets
    dz_dt = z_tp1 - z_t  # (B, 2)
    dzq_dt = dz_dt[:, 0]
    dzp_dt = dz_dt[:, 1]
    
    # Symplectic gradient predictions
    dH_dp, neg_dH_dq = hnn.symplectic_gradient(z_t)
    
    # HNN loss
    hnn_loss = torch.mean((dH_dp - dzq_dt)**2 + (neg_dH_dq + dzp_dt)**2)
    
    # Canonical coordinate loss: ||z_p - (z_q_t - z_q_{t+1})||^2
    # z_t^p should resemble -(z_t^q - z_{t+1}^q) = z_{t+1}^q - z_t^q
    # Actually spec says: ||z_t^p - (z_t^q - z_{t+1}^q)||^2
    cc_loss = torch.mean((z_t[:, 1] - (z_t[:, 0] - z_tp1[:, 0]))**2)
    
    # Total loss
    total_loss = hnn_loss + ae_loss + cc_loss
    
    total_loss.backward()
    optimizer.step()
    
    if (step + 1) % 1000 == 0:
        print(f"Step {step+1}: total={total_loss.item():.6f}, hnn={hnn_loss.item():.6f}, ae={ae_loss.item():.6f}, cc={cc_loss.item():.6f}")

# ============================================================
# Step 9: Evaluate and extract the scalar
# ============================================================
encoder.eval()
hnn.eval()

with torch.no_grad():
    # Compute HNN loss on full training set
    z_t_all = encoder(train_f1_t)
    z_tp1_all = encoder(train_f2_t)
    
    dz_dt_all = z_tp1_all - z_t_all
    dzq_dt_all = dz_dt_all[:, 0]
    dzp_dt_all = dz_dt_all[:, 1]

# Need gradients for symplectic gradient
z_t_eval = encoder(train_f1_t).detach().requires_grad_(True)
H_vals = hnn(z_t_eval)
dH = torch.autograd.grad(H_vals.sum(), z_t_eval, create_graph=False)[0]
dH_dq = dH[:, 0].detach()
dH_dp = dH[:, 1].detach()

# HNN predictions
pred_dzq = dH_dp  # dH/dp
pred_dzp = -dH_dq  # -dH/dq

# HNN train loss (mean over all training samples)
hnn_train_loss = torch.mean((pred_dzq - dzq_dt_all)**2 + (pred_dzp + dzp_dt_all)**2).item()

candidate_result = hnn_train_loss * 1e3

print(f"\nHNN Train Loss: {hnn_train_loss:.8f}")
print(f"HNN Train Loss x 10^3: {candidate_result:.6f}")

import json
json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))