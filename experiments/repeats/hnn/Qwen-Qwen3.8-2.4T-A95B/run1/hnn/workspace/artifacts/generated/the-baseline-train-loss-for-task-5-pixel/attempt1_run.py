import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import json

torch.manual_seed(42)
np.random.seed(42)

# Step 1: Generate Pendulum-v0 data (self-contained, no gym dependency)
# Pendulum-v0: state = (theta, theta_dot), action = torque (0 for baseline)
# dt = 0.05, g = 10.0, m = 1.0, l = 1.0
# theta is angle from downward vertical, wrapped to [-pi, pi]
# Dynamics: theta_ddot = (-3g/(2l)) * sin(theta + pi) + 3/(m*l^2) * torque
# With torque = 0: theta_ddot = (3g/(2l)) * sin(theta)
# Note: Pendulum-v0 uses theta measured from upward vertical in rendering
# but the dynamics equation uses: thddot = -3*g/(2*l) * sin(th) + 3/(m*l^2)*u
# where th is angle from downward position

dt = 0.05
g = 10.0
m = 1.0
l = 1.0
max_torque = 2.0

num_trajectories = 200
frames_per_traj = 100
max_displacement = np.pi / 6.0

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def render_pendulum(theta, size=400):
    """Render pendulum as 400x400x3 image."""
    img = np.zeros((size, size, 3), dtype=np.float64)
    # Background
    img[:, :, :] = 50.0  # dark gray background
    
    # Pendulum arm
    cx, cy = size // 2, size // 2
    # In Pendulum-v0, theta=0 is pointing down
    # The arm endpoint: x = cx + l_pixels * sin(theta), y = cy + l_pixels * cos(theta)
    arm_length = size * 0.35
    # theta measured from downward vertical
    ex = cx + arm_length * np.sin(theta)
    ey = cy + arm_length * np.cos(theta)
    
    # Draw arm as thick line
    num_points = 100
    for i in range(num_points + 1):
        t = i / num_points
        px = int(cx + t * (ex - cx))
        py = int(cy + t * (ey - cy))
        # Draw with thickness
        thickness = 4
        for dx in range(-thickness, thickness + 1):
            for dy in range(-thickness, thickness + 1):
                if dx*dx + dy*dy <= thickness*thickness:
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < size and 0 <= ny < size:
                        img[ny, nx, :] = 200.0
    
    # Draw bob at end
    bob_radius = 12
    for dx in range(-bob_radius, bob_radius + 1):
        for dy in range(-bob_radius, bob_radius + 1):
            if dx*dx + dy*dy <= bob_radius*bob_radius:
                nx, ny = int(ex) + dx, int(ey) + dy
                if 0 <= nx < size and 0 <= ny < size:
                    img[ny, nx, 0] = 255.0
                    img[ny, nx, 1] = 50.0
                    img[ny, nx, 2] = 50.0
    
    return img

def crop_desaturate_downsample(img):
    """Crop center, desaturate, downsample to 28x28x1."""
    size = img.shape[0]
    # Center crop to 200x200 (region containing pendulum)
    crop_size = 200
    start = (size - crop_size) // 2
    cropped = img[start:start+crop_size, start:start+crop_size, :]
    
    # Desaturate (grayscale)
    gray = 0.299 * cropped[:, :, 0] + 0.587 * cropped[:, :, 1] + 0.114 * cropped[:, :, 2]
    
    # Downsample to 28x28 using simple averaging
    h, w = gray.shape
    out_h, out_w = 28, 28
    result = np.zeros((out_h, out_w), dtype=np.float64)
    for i in range(out_h):
        for j in range(out_w):
            i_start = int(i * h / out_h)
            i_end = int((i + 1) * h / out_h)
            j_start = int(j * w / out_w)
            j_end = int((j + 1) * w / out_w)
            result[i, j] = gray[i_start:i_end, j_start:j_end].mean()
    
    return result / 255.0  # Normalize to [0, 1]

# Generate trajectories
print("Generating trajectories...")
all_frames = []  # shape: (num_traj, frames_per_traj, 28, 28)

for traj_idx in range(num_trajectories):
    # Sample initial conditions with max displacement pi/6
    theta = np.random.uniform(-max_displacement, max_displacement)
    theta_dot = np.random.uniform(-1.0, 1.0)
    
    frames = []
    for step in range(frames_per_traj):
        # Render
        img = render_pendulum(theta)
        processed = crop_desaturate_downsample(img)
        frames.append(processed)
        
        # Dynamics with zero torque
        # Pendulum-v0: thddot = -3*g/(2*l) * sin(th) + 3/(m*l^2)*u
        # where th is measured such that th=0 is hanging down
        # Actually in gym Pendulum-v0, the state angle is from upward vertical
        # thddot = (-3*g/(2*l)) * sin(th + pi) + 3/(m*l^2)*u
        # With u=0: thddot = (3*g/(2*l)) * sin(th)
        # Let me use the standard: angle from downward, torque=0
        # thddot = -(3*g/(2*l)) * sin(theta)
        theta_ddot = -(3.0 * g / (2.0 * l)) * np.sin(theta)
        
        # Semi-implicit Euler (as in gym)
        theta_dot = theta_dot + theta_ddot * dt
        theta_dot = np.clip(theta_dot, -8.0, 8.0)
        theta = theta + theta_dot * dt
        theta = wrap_angle(theta)
    
    all_frames.append(np.array(frames))
    if (traj_idx + 1) % 50 == 0:
        print(f"  Generated {traj_idx + 1}/{num_trajectories} trajectories")

all_frames = np.array(all_frames)  # (200, 100, 28, 28)

# Create consecutive pairs: input is (frame_t, frame_{t+1}) stacked as channels
# Shape: (num_traj * 99, 28, 28, 2)
print("Creating paired inputs...")
paired_inputs = []
for traj_idx in range(num_trajectories):
    for t in range(frames_per_traj - 1):
        pair = np.stack([all_frames[traj_idx, t], all_frames[traj_idx, t + 1]], axis=-1)
        paired_inputs.append(pair)

paired_inputs = np.array(paired_inputs)  # (19800, 28, 28, 2)
print(f"Total paired observations: {paired_inputs.shape[0]}")

# Train/test split: 160 trajectories train, 40 test
train_pairs = paired_inputs[:160 * 99]  # 15840
test_pairs = paired_inputs[160 * 99:]   # 3960

# Flatten for network input
train_flat = train_pairs.reshape(-1, 1568).astype(np.float32)
test_flat = test_pairs.reshape(-1, 1568).astype(np.float32)

# Step 2: Build Autoencoder
print("Building autoencoder...")

class ResidualFCBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None
    
    def forward(self, x):
        out = self.relu(self.fc(x))
        if self.residual is not None:
            out = out + self.residual(x)
        else:
            out = out + x
        return out

class Encoder(nn.Module):
    def __init__(self, input_dim=1568, hidden_dim=200, latent_dim=2):
        super().__init__()
        self.layer1 = ResidualFCBlock(input_dim, hidden_dim)
        self.layer2 = ResidualFCBlock(hidden_dim, hidden_dim)
        self.layer3 = ResidualFCBlock(hidden_dim, hidden_dim)
        self.layer4 = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

class Decoder(nn.Module):
    def __init__(self, latent_dim=2, hidden_dim=200, output_dim=1568):
        super().__init__()
        self.layer1 = ResidualFCBlock(latent_dim, hidden_dim)
        self.layer2 = ResidualFCBlock(hidden_dim, hidden_dim)
        self.layer3 = ResidualFCBlock(hidden_dim, hidden_dim)
        self.layer4 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

# Step 3: Build baseline dynamics network
print("Building baseline dynamics network...")

class BaselineDynamics(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=200, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.tanh = nn.Tanh()
    
    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

encoder = Encoder()
decoder = Decoder()
dynamics = BaselineDynamics()

# Step 4: Compute finite-difference targets
# Targets are computed during training since encoder changes
# dz/dt = (z_{t+1} - z_t) / dt where dt = 0.05

# Step 5 & 6: Joint training
print("Training...")

# Convert to tensors
train_tensor = torch.FloatTensor(train_flat)

# Optimizer
all_params = list(encoder.parameters()) + list(decoder.parameters()) + list(dynamics.parameters())
optimizer = optim.Adam(all_params, lr=1e-3, weight_decay=1e-5)

batch_size = 200
num_steps = 10000
n_train = train_tensor.shape[0]

# Precompute frame pairs for CC loss
# For CC loss: z_t^p should approximate z_t^q - z_{t+1}^q
# We need consecutive latent codes

for step in range(num_steps):
    # Sample batch
    indices = torch.randint(0, n_train, (batch_size,))
    batch = train_tensor[indices]  # (batch_size, 1568)
    
    # Split into frame_t and frame_{t+1}
    frame_t = batch[:, :784]   # first 28*28 = 784 values
    frame_tp1 = batch[:, 784:]  # second 28*28 = 784 values
    
    # Encode both frames
    z_t = encoder(frame_t)      # (batch_size, 2)
    z_tp1 = encoder(frame_tp1)  # (batch_size, 2)
    
    # Finite difference target: dz/dt = (z_{t+1} - z_t) / dt
    dz_dt_target = (z_tp1 - z_t) / dt  # dt = 0.05
    
    # Baseline dynamics prediction
    dz_dt_pred = dynamics(z_t)
    
    # Loss 1: Baseline dynamics loss (MSE)
    L_baseline = torch.mean(torch.sum((dz_dt_pred - dz_dt_target) ** 2, dim=1))
    
    # Loss 2: Autoencoder reconstruction loss
    x_recon = decoder(z_t)
    L_AE = torch.mean(torch.sum((frame_t - x_recon) ** 2, dim=1))
    
    # Also reconstruct frame_{t+1}
    x_tp1_recon = decoder(z_tp1)
    L_AE += torch.mean(torch.sum((frame_tp1 - x_tp1_recon) ** 2, dim=1))
    
    # Loss 3: Canonical coordinate loss (Equation 7)
    # L_CC = || z_t^p - (z_t^q - z_{t+1}^q) ||^2
    z_t_q = z_t[:, 0:1]
    z_t_p = z_t[:, 1:2]
    z_tp1_q = z_tp1[:, 0:1]
    L_CC = torch.mean((z_t_p - (z_t_q - z_tp1_q)) ** 2)
    
    # Total loss
    total_loss = L_baseline + L_AE + L_CC
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    if (step + 1) % 1000 == 0:
        print(f"  Step {step+1}/{num_steps}, Loss: {total_loss.item():.6f}, "
              f"Dynamics: {L_baseline.item():.6f}, AE: {L_AE.item():.6f}, CC: {L_CC.item():.6f}")

# Step 7: Evaluate baseline dynamics L2 loss on training set
print("Evaluating...")
encoder.eval()
dynamics.eval()

with torch.no_grad():
    total_mse = 0.0
    eval_batch_size = 1000
    n_batches = (n_train + eval_batch_size - 1) // eval_batch_size
    
    for i in range(n_batches):
        start_idx = i * eval_batch_size
        end_idx = min((i + 1) * eval_batch_size, n_train)
        batch = train_tensor[start_idx:end_idx]
        
        frame_t = batch[:, :784]
        frame_tp1 = batch[:, 784:]
        
        z_t = encoder(frame_t)
        z_tp1 = encoder(frame_tp1)
        
        dz_dt_target = (z_tp1 - z_t) / dt
        dz_dt_pred = dynamics(z_t)
        
        # MSE per sample (sum over 2-dim latent space)
        mse = torch.sum((dz_dt_pred - dz_dt_target) ** 2, dim=1)
        total_mse += mse.sum().item()
    
    L_train = total_mse / n_train

print(f"L_train (raw): {L_train}")
print(f"L_train * 10^3: {L_train * 1000}")

# Step 8: Write result
candidate_result = float(L_train * 1000.0)
print(f"candidate_result: {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))