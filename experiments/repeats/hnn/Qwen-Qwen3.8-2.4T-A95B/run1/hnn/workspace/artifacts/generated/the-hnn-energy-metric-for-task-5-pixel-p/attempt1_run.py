import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp
import json

np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: Set up Pendulum-v0 data pipeline
# ============================================================
# Since we cannot use gym (not in allowed packages), we simulate
# the pendulum dynamics directly.
# Pendulum-v0: state = [theta, theta_dot], dt=0.05
# With zero torque: theta_ddot = -g/l * sin(theta) - damping * theta_dot
# g=10.0, l=1.0, damping=0.0 (Pendulum-v0 has no damping by default)
# Actually Pendulum-v0: theta_ddot = (-3g/(2l) * sin(theta) - 3*mu/(m*l^2)*theta_dot + 3/(m*l^2)*torque)
# With m=1, l=1, mu=0 (no friction in standard), torque=0:
# theta_ddot = -1.5*g*sin(theta) = -15*sin(theta)
# Max displacement: pi/6

dt_env = 0.05
g = 10.0
num_traj = 200
num_frames = 100
max_disp = np.pi / 6.0

def simulate_pendulum(theta0, omega0, num_steps, dt):
    """Simulate pendulum with zero torque."""
    thetas = np.zeros(num_steps)
    omegas = np.zeros(num_steps)
    thetas[0] = theta0
    omegas[0] = omega0
    for i in range(1, num_steps):
        # RK4 integration of pendulum dynamics
        def deriv(th, om):
            return om, -1.5 * g * np.sin(th)
        
        k1_th, k1_om = deriv(thetas[i-1], omegas[i-1])
        k2_th, k2_om = deriv(thetas[i-1] + 0.5*dt*k1_th, omegas[i-1] + 0.5*dt*k1_om)
        k3_th, k3_om = deriv(thetas[i-1] + 0.5*dt*k2_th, omegas[i-1] + 0.5*dt*k2_om)
        k4_th, k4_om = deriv(thetas[i-1] + dt*k3_th, omegas[i-1] + dt*k3_om)
        
        thetas[i] = thetas[i-1] + dt/6.0*(k1_th + 2*k2_th + 2*k3_th + k4_th)
        omegas[i] = omegas[i-1] + dt/6.0*(k1_om + 2*k2_om + 2*k3_om + k4_om)
    return thetas, omegas

def render_pendulum(theta, size=400):
    """Render pendulum as a simple image (line from center)."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    length = size // 3
    # Pendulum angle: theta=0 is pointing down in gym
    # In image coords: x = cx + length*sin(theta), y = cy + length*cos(theta)
    ex = int(cx + length * np.sin(theta))
    ey = int(cy + length * np.cos(theta))
    # Draw line using simple Bresenham-like approach
    num_pts = 100
    for i in range(num_pts + 1):
        t = i / num_pts
        px = int(cx + t * (ex - cx))
        py = int(cy + t * (ey - cy))
        # Draw a small circle for thickness
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx, ny = px + dx, py + dy
                if 0 <= nx < size and 0 <= ny < size:
                    img[ny, nx, :] = 255.0
    # Draw pivot
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < size and 0 <= ny < size:
                img[ny, nx, :] = 200.0
    return img

def preprocess_frame(img):
    """Crop, desaturate, downsample to 28x28x1."""
    # Center crop to 200x200 (region containing pendulum)
    h, w = img.shape[:2]
    crop_size = 200
    start_h = (h - crop_size) // 2
    start_w = (w - crop_size) // 2
    cropped = img[start_h:start_h+crop_size, start_w:start_w+crop_size, :]
    
    # Desaturate: luminance
    gray = 0.299 * cropped[:,:,0] + 0.587 * cropped[:,:,1] + 0.114 * cropped[:,:,2]
    
    # Downsample to 28x28 using simple averaging
    from scipy.ndimage import zoom
    small = zoom(gray, 28.0 / crop_size, order=1)
    
    # Normalize to [0, 1]
    small = small / 255.0
    return small.reshape(28, 28, 1).astype(np.float32)

print("Generating trajectories...")
all_frames = np.zeros((num_traj, num_frames, 28, 28, 1), dtype=np.float32)

for traj_idx in range(num_traj):
    theta0 = np.random.uniform(-max_disp, max_disp)
    omega0 = np.random.uniform(-1.0, 1.0)
    thetas, omegas = simulate_pendulum(theta0, omega0, num_frames, dt_env)
    
    for frame_idx in range(num_frames):
        img = render_pendulum(thetas[frame_idx])
        all_frames[traj_idx, frame_idx] = preprocess_frame(img)

# Concatenate successive frames: input shape batch x 28 x 28 x 2
# For each trajectory, we get 99 pairs
all_pairs = np.zeros((num_traj, num_frames - 1, 28, 28, 2), dtype=np.float32)
for i in range(num_traj):
    for j in range(num_frames - 1):
        all_pairs[i, j, :, :, 0] = all_frames[i, j, :, :, 0]
        all_pairs[i, j, :, :, 1] = all_frames[i, j + 1, :, :, 0]

# 80/20 split
train_indices = np.arange(160)
test_indices = np.arange(160, 200)

train_frames = all_frames[train_indices]  # (160, 100, 28, 28, 1)
test_frames = all_frames[test_indices]    # (40, 100, 28, 28, 1)
train_pairs = all_pairs[train_indices]    # (160, 99, 28, 28, 2)
test_pairs = all_pairs[test_indices]      # (40, 99, 28, 28, 2)

print("Data generation complete.")

# ============================================================
# Step 2: Build autoencoder
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
    
    def forward(self, x):
        residual = x
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        return F.relu(out + residual)

class Encoder(nn.Module):
    def __init__(self, input_dim=784*2, hidden_dim=200, latent_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.res1 = ResidualBlock(hidden_dim)
        self.res2 = ResidualBlock(hidden_dim)
        self.res3 = ResidualBlock(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.fc_out(x)
        return x

class Decoder(nn.Module):
    def __init__(self, latent_dim=2, hidden_dim=200, output_dim=784):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.res1 = ResidualBlock(hidden_dim)
        self.res2 = ResidualBlock(hidden_dim)
        self.res3 = ResidualBlock(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, z):
        x = F.relu(self.fc1(z))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.fc_out(x)
        return x

encoder = Encoder(input_dim=784*2, hidden_dim=200, latent_dim=2)
decoder = Decoder(latent_dim=2, hidden_dim=200, output_dim=784)

# ============================================================
# Step 3: Build HNN and Baseline models
# ============================================================
class HNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=200):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, z):
        x = torch.tanh(self.fc1(z))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def symplectic_gradient(self, z):
        z = z.requires_grad_(True)
        H = self.forward(z)
        dH = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
        dH_dq = dH[:, 0]  # partial H / partial z_q
        dH_dp = dH[:, 1]  # partial H / partial z_p
        # dz_q/dt = dH/dz_p, dz_p/dt = -dH/dz_q
        dzdt = torch.stack([dH_dp, -dH_dq], dim=-1)
        return dzdt

class BaselineNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=200):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 2)
    
    def forward(self, z):
        x = torch.tanh(self.fc1(z))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

hnn = HNN(input_dim=2, hidden_dim=200)

# ============================================================
# Step 4: Implement combined training loop
# ============================================================
# Prepare training data as tensors
# Flatten pairs for encoder input
train_pairs_flat = train_pairs.reshape(-1, 28, 28, 2)  # (160*99, 28, 28, 2)
train_frames_flat = train_frames[:, :-1].reshape(-1, 28, 28, 1)  # target for reconstruction (first frame)
train_frames_next_flat = train_frames[:, 1:].reshape(-1, 28, 28, 1)  # next frame

# Convert to torch
train_pairs_t = torch.from_numpy(train_pairs_flat)
train_frames_t = torch.from_numpy(train_frames_flat)
train_frames_next_t = torch.from_numpy(train_frames_next_flat)

# All model parameters
all_params = list(encoder.parameters()) + list(decoder.parameters()) + list(hnn.parameters())
optimizer = torch.optim.Adam(all_params, lr=1e-3, weight_decay=1e-5)

batch_size = 200
num_steps = 10000
total_samples = train_pairs_t.shape[0]

print("Training...")
for step in range(num_steps):
    # Sample batch
    idx = np.random.choice(total_samples, batch_size, replace=False)
    batch_pairs = train_pairs_t[idx]
    batch_frames = train_frames_t[idx]
    batch_frames_next = train_frames_next_t[idx]
    
    # Encode both frames
    z_t = encoder(batch_pairs)  # (batch, 2) - encode concatenated pair
    
    # For finite differences, encode individual frames
    # z_t from first frame, z_{t+1} from second frame
    batch_frame1 = batch_pairs[:, :, :, 0:1]  # (batch, 28, 28, 1)
    batch_frame2 = batch_pairs[:, :, :, 1:2]  # (batch, 28, 28, 1)
    
    # Create concatenated inputs for individual frames (pad with zeros or use frame itself)
    # Actually, encoder takes 28x28x2 input. For individual frames, we need pairs.
    # Use z_t from the pair as the latent at time t
    # For z_{t+1}, we need the next pair - approximate with finite diff from pair encoding
    
    # Simpler: encode the pair to get z_t, use finite difference from consecutive pairs
    # But we only have one pair per sample. Let's use the pair structure:
    # z_t = encode(frame_t, frame_{t+1}) gives latent at time t
    # For finite difference: dz/dt ≈ z_{t+1} - z_t (dt=1)
    # We approximate z_{t+1} by encoding (frame_{t+1}, frame_{t+2}) but we don't have frame_{t+2}
    # Instead, use the canonical coordinates loss and HNN loss with available data
    
    # Alternative approach: encode frame_t alone (with zero padding for second channel)
    # and frame_{t+1} alone, compute finite difference
    batch_input_t = torch.cat([batch_frame1, torch.zeros_like(batch_frame1)], dim=-1)
    batch_input_tp1 = torch.cat([batch_frame2, torch.zeros_like(batch_frame2)], dim=-1)
    
    z_t_ind = encoder(batch_input_t)
    z_tp1_ind = encoder(batch_input_tp1)
    
    # Finite difference: dz/dt = z_{t+1} - z_t (dt=1)
    dzdt_fd = z_tp1_ind - z_t_ind  # (batch, 2)
    
    # Autoencoder loss: reconstruct frame_t from z_t_ind
    recon_t = decoder(z_t_ind)
    ae_loss = F.mse_loss(recon_t, batch_frame1.reshape(batch_size, -1))
    
    # Also reconstruct frame_{t+1}
    recon_tp1 = decoder(z_tp1_ind)
    ae_loss += F.mse_loss(recon_tp1, batch_frame2.reshape(batch_size, -1))
    
    # HNN loss: symplectic gradient should match finite differences
    z_for_hnn = z_t_ind.detach().requires_grad_(True)
    H = hnn(z_for_hnn)
    dH = torch.autograd.grad(H.sum(), z_for_hnn, create_graph=True)[0]
    # dz_q/dt = dH/dz_p, dz_p/dt = -dH/dz_q
    pred_dzdt = torch.stack([dH[:, 1], -dH[:, 0]], dim=-1)
    hnn_loss = F.mse_loss(pred_dzdt, dzdt_fd.detach())
    
    # Canonical coordinates loss: ||z_t^p - (z_t^q - z_{t+1}^q)||^2
    # z_t^p is momentum, z_t^q is position
    cc_loss = F.mse_loss(z_t_ind[:, 1], z_t_ind[:, 0] - z_tp1_ind[:, 0])
    
    # Total loss
    loss = hnn_loss + ae_loss + cc_loss
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (step + 1) % 1000 == 0:
        print(f"Step {step+1}/{num_steps}, Loss: {loss.item():.6f}, "
              f"HNN: {hnn_loss.item():.4f}, AE: {ae_loss.item():.4f}, CC: {cc_loss.item():.4f}")

print("Training complete.")

# ============================================================
# Step 5: Implement integration and decoding for evaluation
# ============================================================
encoder.eval()
decoder.eval()
hnn.eval()

def hnn_dynamics(t, z_np):
    """Dynamics function for scipy integrate."""
    z_t = torch.from_numpy(z_np.reshape(1, 2)).float()
    z_t.requires_grad_(True)
    H = hnn(z_t)
    dH = torch.autograd.grad(H.sum(), z_t, create_graph=False)[0]
    dzdt = np.array([dH[0, 1].item(), -dH[0, 0].item()])
    return dzdt

# Evaluate on test trajectories
# Use multiple test trajectories and average
num_test_eval = 10  # evaluate on 10 test trajectories
test_indices_eval = np.random.choice(40, num_test_eval, replace=False)

all_mse = []

for eval_idx in test_indices_eval:
    traj = test_frames[eval_idx]  # (100, 28, 28, 1)
    
    # Get initial latent code z_0
    frame0 = traj[0]  # (28, 28, 1)
    # Create input for encoder (pad second channel with zeros)
    input0 = np.concatenate([frame0, np.zeros_like(frame0)], axis=-1)  # (28, 28, 2)
    input0_t = torch.from_numpy(input0.reshape(1, 28, 28, 2)).float()
    
    with torch.no_grad():
        z0 = encoder(input0_t).numpy().flatten()
    
    # Integrate in latent space for 99 steps (100 frames total, dt=1 per frame)
    t_span = (0, 99)
    t_eval = np.arange(100, dtype=np.float64)
    
    sol = solve_ivp(hnn_dynamics, t_span, z0, method='RK45',
                    rtol=1e-9, atol=1e-9, t_eval=t_eval)
    
    if not sol.success:
        print(f"Integration failed for test traj {eval_idx}: {sol.message}")
        continue
    
    z_traj = sol.y.T  # (100, 2)
    
    # Decode to pixel space
    with torch.no_grad():
        z_traj_t = torch.from_numpy(z_traj).float()
        decoded = decoder(z_traj_t).numpy()  # (100, 784)
    
    # Ground truth pixels
    gt_pixels = traj.reshape(100, -1)  # (100, 784)
    
    # Compute MSE: (1/(T*D)) * sum ||x_hat - x||^2
    T = 100
    D = 784
    mse = np.sum((decoded - gt_pixels) ** 2) / (T * D)
    all_mse.append(mse)

# ============================================================
# Step 6: Compute energy MSE and write candidate_result
# ============================================================
mean_mse = np.mean(all_mse)
candidate_result = float(mean_mse * 1e3)

print(f"\nEnergy MSE (mean over {len(all_mse)} test trajectories): {mean_mse:.8f}")
print(f"Energy MSE x 10^3: {candidate_result:.6f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
print("Result written to candidate.json")