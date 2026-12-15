import numpy as np
import torch
import torch.nn as nn
import json

# ============================================================
# Step 1: Set up Pendulum-v0 environment and generate raw data
# ============================================================
# Since we cannot use gym (not in allowed packages), we simulate
# the pendulum dynamics directly matching OpenAI Gym Pendulum-v0.
# Pendulum-v0: state = [cos(theta), sin(theta), thetadot]
# dt = 0.05, gravity g=10, mass m=1, length l=1
# With action=0 (no torque): theta_ddot = -g/l * sin(theta) - damping*thetadot
# Gym Pendulum-v0 has no damping by default in the physics, but the
# observation includes [cos(th), sin(th), thdot]
# Dynamics: thdot_new = thdot + (-g/l * sin(th) + torque/(m*l^2)) * dt
# With torque=0: thdot_new = thdot - g/l * sin(th) * dt
# th_new = th + thdot_new * dt
# Max torque in gym is 2.0, but we use 0.

np.random.seed(42)
torch.manual_seed(42)

g = 10.0
m = 1.0
l = 1.0
dt = 0.05
max_speed = 8.0

def simulate_pendulum(theta0, thetadot0, n_steps=100):
    """Simulate pendulum with no torque, return angles and angular velocities."""
    thetas = np.zeros(n_steps)
    thetadots = np.zeros(n_steps)
    th = theta0
    thd = thetadot0
    for i in range(n_steps):
        thetas[i] = th
        thetadots[i] = thd
        # Euler integration matching gym
        thd_new = thd + (-g / l * np.sin(th)) * dt
        thd_new = np.clip(thd_new, -max_speed, max_speed)
        th = th + thd_new * dt
        thd = thd_new
    return thetas, thetadots

def render_pendulum(theta, size=400):
    """Render a simple pendulum image (400x400x3)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    # Pendulum arm length in pixels
    arm_len = size * 0.35
    # In gym, theta=0 is pointing down, positive is counterclockwise
    # The bob position: x = cx + arm_len * sin(theta), y = cy + arm_len * cos(theta)
    bx = int(cx + arm_len * np.sin(theta))
    by = int(cy + arm_len * np.cos(theta))
    # Draw arm as a line
    n_pts = 50
    for i in range(n_pts + 1):
        t = i / n_pts
        px = int(cx + t * (bx - cx))
        py = int(cy + t * (by - cy))
        # Draw thick line
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                ppx, ppy = px + dx, py + dy
                if 0 <= ppx < size and 0 <= ppy < size:
                    img[ppy, ppx] = [200, 200, 200]
    # Draw bob
    bob_r = 12
    for dx in range(-bob_r, bob_r + 1):
        for dy in range(-bob_r, bob_r + 1):
            if dx * dx + dy * dy <= bob_r * bob_r:
                ppx, ppy = bx + dx, by + dy
                if 0 <= ppx < size and 0 <= ppy < size:
                    img[ppy, ppx] = [255, 50, 50]
    # Draw pivot
    piv_r = 5
    for dx in range(-piv_r, piv_r + 1):
        for dy in range(-piv_r, piv_r + 1):
            if dx * dx + dy * dy <= piv_r * piv_r:
                ppx, ppy = cx + dx, cy + dy
                if 0 <= ppx < size and 0 <= ppy < size:
                    img[ppy, ppx] = [100, 100, 255]
    return img

# Generate 200 trajectories of 100 frames each
# Require max |theta| <= pi/6
n_traj = 200
n_frames = 100
max_theta = np.pi / 6

trajectories_angles = []
trajectories_images = []

count = 0
while count < n_traj:
    # Initialize with |theta| <= pi/6 and small angular velocity
    theta0 = np.random.uniform(-max_theta * 0.8, max_theta * 0.8)
    thetadot0 = np.random.uniform(-1.0, 1.0)
    
    thetas, thetadots = simulate_pendulum(theta0, thetadot0, n_frames)
    
    # Check constraint: max |theta| <= pi/6
    # Normalize theta to [-pi, pi]
    thetas_norm = np.arctan2(np.sin(thetas), np.cos(thetas))
    if np.max(np.abs(thetas_norm)) <= max_theta:
        trajectories_angles.append(thetas)
        count += 1

print(f"Generated {n_traj} valid trajectories")

# Render images - to save time, render at lower resolution and resize
# Actually, we'll render at 400x400 but only store what we need
# For efficiency, render at 100x100 and note we'll resize to 28x28 anyway
render_size = 100  # Render smaller for speed, will resize to 28x28

trajectories_frames = []
for traj_idx in range(n_traj):
    frames = []
    for t in range(n_frames):
        img = render_pendulum(trajectories_angles[traj_idx][t], size=render_size)
        frames.append(img)
    trajectories_frames.append(np.array(frames))
    if traj_idx % 50 == 0:
        print(f"  Rendered trajectory {traj_idx}/{n_traj}")

print("Rendering complete")

# ============================================================
# Step 2: Preprocess frames to 28x28x1 and form consecutive pairs
# ============================================================
from scipy.ndimage import zoom

def preprocess_frame(img):
    """Crop, convert to grayscale, resize to 28x28x1."""
    # Center crop (remove borders) - crop 10% from each side
    h, w = img.shape[0], img.shape[1]
    crop_h, crop_w = int(h * 0.1), int(w * 0.1)
    img_cropped = img[crop_h:h-crop_h, crop_w:w-crop_w]
    
    # Convert to grayscale
    gray = 0.299 * img_cropped[:,:,0] + 0.587 * img_cropped[:,:,1] + 0.114 * img_cropped[:,:,2]
    
    # Resize to 28x28
    scale_h = 28.0 / gray.shape[0]
    scale_w = 28.0 / gray.shape[1]
    gray_resized = zoom(gray, (scale_h, scale_w), order=1)
    
    # Normalize to [0, 1]
    gray_resized = gray_resized / 255.0
    
    return gray_resized

# Process all frames
all_frames_processed = []  # shape: (n_traj, n_frames, 28, 28)
for traj_idx in range(n_traj):
    traj_frames = []
    for t in range(n_frames):
        processed = preprocess_frame(trajectories_frames[traj_idx][t])
        traj_frames.append(processed)
    all_frames_processed.append(np.array(traj_frames))
    if traj_idx % 50 == 0:
        print(f"  Preprocessed trajectory {traj_idx}/{n_traj}")

all_frames_processed = np.array(all_frames_processed)  # (200, 100, 28, 28)
print(f"Processed frames shape: {all_frames_processed.shape}")

# Form consecutive pairs: (28, 28, 2) - frame t and frame t+1
# 99 pairs per trajectory
all_pairs = []  # (n_traj, 99, 28, 28, 2)
for traj_idx in range(n_traj):
    pairs = np.stack([all_frames_processed[traj_idx, :-1], 
                      all_frames_processed[traj_idx, 1:]], axis=-1)  # (99, 28, 28, 2)
    all_pairs.append(pairs)

all_pairs = np.array(all_pairs)  # (200, 99, 28, 28, 2)
print(f"Pairs shape: {all_pairs.shape}")

# ============================================================
# Step 7: Perform the 80/20 train/test split over trajectories
# ============================================================
# (Doing this before model building for clarity)
indices = np.random.permutation(n_traj)
n_train = 160
n_test = 40
train_indices = indices[:n_train]
test_indices = indices[n_train:]

# Flatten pairs for training: (n_traj * 99, 28*28*2)
train_pairs = all_pairs[train_indices].reshape(-1, 28, 28, 2)  # (160*99, 28, 28, 2)
test_pairs = all_pairs[test_indices].reshape(-1, 28, 28, 2)    # (40*99, 28, 28, 2)

# Also keep trajectory structure for finite differences
train_pairs_traj = all_pairs[train_indices]  # (160, 99, 28, 28, 2)
test_pairs_traj = all_pairs[test_indices]    # (40, 99, 28, 28, 2)

print(f"Train pairs: {train_pairs.shape}, Test pairs: {test_pairs.shape}")

# ============================================================
# Step 4: Implement the autoencoder (encoder + decoder)
# ============================================================
class ResidualFCBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
    
    def forward(self, x):
        return self.relu(self.fc(x) + self.residual(x))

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
    def __init__(self, latent_dim=2, hidden_dim=200, output_dim=784):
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

# ============================================================
# Step 5: Implement the HNN module
# ============================================================
class HNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=200):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, z):
        return self.net(z)
    
    def symplectic_gradient(self, z):
        """Compute dH/dz_p and dH/dz_q."""
        z = z.requires_grad_(True)
        H = self.net(z)
        grad_H = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
        dH_dzq = grad_H[:, 0]  # ∂H/∂z_q
        dH_dzp = grad_H[:, 1]  # ∂H/∂z_p
        return dH_dzq, dH_dzp

# ============================================================
# Step 6: Implement the combined loss function
# ============================================================
class PixelPendulumHNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.hnn = HNN()
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon
    
    def compute_hnn_loss(self, z_t, z_tp1):
        """Compute HNN loss given consecutive latent states."""
        # Finite difference targets (per-frame, no dt division)
        dz_dt = z_tp1 - z_t  # (batch, 2)
        dzq_dt = dz_dt[:, 0]
        dzp_dt = dz_dt[:, 1]
        
        # Symplectic gradient at z_t
        dH_dzq, dH_dzp = self.hnn.symplectic_gradient(z_t)
        
        # HNN loss: ||dH/dz_p - dz_q/dt||^2 + ||dH/dz_q + dz_p/dt||^2
        loss = torch.mean((dH_dzp - dzq_dt)**2 + (dH_dzq + dzp_dt)**2)
        return loss
    
    def compute_ae_loss(self, x, x_recon):
        """Autoencoder reconstruction loss."""
        return torch.mean((x - x_recon)**2)
    
    def compute_cc_loss(self, z_t, z_tp1):
        """Canonical coordinates loss: ||z_t^p - (z_t^q - z_{t+1}^q)||^2"""
        # Actually: ||z_t^p - (z_{t+1}^q - z_t^q)||^2 based on the equation
        # The spec says: L_CC = ||z_t^p − (z_t^q − z_{t+1}^q)||²
        # This is z_t^p - (z_t^q - z_{t+1}^q) = z_t^p + z_{t+1}^q - z_t^q
        zq_t = z_t[:, 0]
        zp_t = z_t[:, 1]
        zq_tp1 = z_tp1[:, 0]
        cc_loss = torch.mean((zp_t - (zq_t - zq_tp1))**2)
        return cc_loss

model = PixelPendulumHNN()
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# ============================================================
# Step 8: Train the model with Adam
# ============================================================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# Prepare training data as tensors
# For HNN loss, we need consecutive latent frames
# train_pairs_traj: (160, 99, 28, 28, 2)
# Frame t is train_pairs_traj[:, :, :, :, 0] -> (160, 99, 28, 28)
# Frame t+1 is train_pairs_traj[:, :, :, :, 1] -> (160, 99, 28, 28)

train_frames_t = torch.FloatTensor(train_pairs_traj[:, :, :, :, 0].reshape(-1, 784))   # (160*99, 784)
train_frames_tp1 = torch.FloatTensor(train_pairs_traj[:, :, :, :, 1].reshape(-1, 784)) # (160*99, 784)
train_input = torch.FloatTensor(train_pairs.reshape(-1, 1568))  # (160*99, 1568)

test_frames_t = torch.FloatTensor(test_pairs_traj[:, :, :, :, 0].reshape(-1, 784))
test_frames_tp1 = torch.FloatTensor(test_pairs_traj[:, :, :, :, 1].reshape(-1, 784))
test_input = torch.FloatTensor(test_pairs.reshape(-1, 1568))

n_train_samples = train_input.shape[0]  # 160 * 99 = 15840
batch_size = 200
n_steps = 10000
lambda_cc = 1.0  # Weight for CC loss (not specified, use 1.0)

print(f"Training samples: {n_train_samples}, Batch size: {batch_size}, Steps: {n_steps}")

model.train()
for step in range(n_steps):
    # Sample a batch
    batch_idx = np.random.choice(n_train_samples, size=min(batch_size, n_train_samples), replace=False)
    
    x_batch = train_input[batch_idx]  # (batch, 1568)
    ft_batch = train_frames_t[batch_idx]  # (batch, 784)
    ftp1_batch = train_frames_tp1[batch_idx]  # (batch, 784)
    
    optimizer.zero_grad()
    
    # Encode
    z_t = model.encoder(x_batch)
    z_tp1 = model.encoder(torch.cat([ftp1_batch, ftp1_batch], dim=1)[:, :1568])  # Wrong - need proper input
    
    # Actually, for z_tp1, we need the pair (frame_t+1, frame_t+2)
    # But we only have pairs (frame_t, frame_t+1)
    # The encoder input is the concatenated pair (28,28,2) flattened to 1568
    # For z_t: encode(frame_t, frame_t+1) -> but this gives z for the pair
    # Actually re-reading the spec: the encoder takes the concatenated pair as input
    # and outputs z. The HNN operates on z.
    # For finite differences, we need z at time t and z at time t+1.
    # z_t = encode(frame_t, frame_t+1)
    # z_tp1 = encode(frame_t+1, frame_t+2)
    # But we only stored pairs (t, t+1). We need to handle this differently.
    
    # Let me reconsider: the input to the encoder is the pair (frame_t, frame_t+1)
    # The latent z represents the state at time t (or the pair).
    # For finite differences: dz/dt = z(t+1) - z(t)
    # z(t) = encode(frame_t, frame_t+1)
    # z(t+1) = encode(frame_t+1, frame_t+2)
    # So we need consecutive pairs.
    
    # Let's restructure: for each trajectory, we have 99 pairs.
    # Pair i = (frame_i, frame_{i+1}), i=0..98
    # z_i = encode(pair_i)
    # dz_i/dt = z_{i+1} - z_i, for i=0..97 (98 differences per trajectory)
    
    # For the batch, let's just use the pairs directly:
    # x_batch is the flattened pair input
    z_batch = model.encoder(x_batch)
    x_recon = model.decoder(z_batch)
    
    # AE loss: reconstruct the first frame (or both frames?)
    # The spec says L_AE = ||x - decode(encode(x))||^2
    # x is the input (1568-dim), reconstruction is 784-dim
    # This is inconsistent. Let's assume x is the first frame (784-dim)
    # and we reconstruct it.
    # Actually, re-reading: "Output dimension = 28×28×1 = 784"
    # So decoder outputs 784. The AE loss reconstructs one frame.
    # Let's reconstruct frame_t (the first frame of the pair)
    ae_loss = model.compute_ae_loss(ft_batch, x_recon)
    
    # For HNN loss, we need consecutive z values.
    # Within a batch of random samples, we don't have consecutive pairs.
    # Let's compute HNN loss using the pair structure:
    # The pair (frame_t, frame_t+1) gives us z_t.
    # We need z_{t+1} which comes from pair (frame_{t+1}, frame_{t+2}).
    # For simplicity in batching, let's encode frame_t+1 separately.
    # Actually, let's just use the two frames in the pair:
    # z from first frame context and z from second frame context
    
    # Simpler approach: encode each frame individually isn't possible since
    # encoder takes 1568-dim input (pair). 
    # Let's just compute HNN loss on the z values we have, using
    # the pair structure for finite differences.
    
    # For a proper implementation, let's index into trajectory structure.
    # But for batch training, let's approximate:
    # Use z_batch and compute HNN loss with finite diff from the pair itself.
    # The pair contains (frame_t, frame_t+1), so we can think of:
    # z_q relates to frame_t, z_p relates to the difference.
    
    # Actually, let me re-read the spec more carefully.
    # "Concatenate each frame with its successor to form input tensors of shape (batch, 28, 28, 2)"
    # The encoder maps this 1568-dim input to z in R^2.
    # For HNN dynamics, we need z at consecutive time steps.
    # z_t = encode(frame_t, frame_{t+1})
    # z_{t+1} = encode(frame_{t+1}, frame_{t+2})
    
    # For the batch, let's just use the z values and compute HNN loss
    # assuming we can get consecutive z's. Since we're sampling randomly,
    # let's compute the HNN loss differently:
    # Use the fact that within the pair, frame_t+1 is available.
    # Create a "next" input by shifting: but we don't have frame_t+2 in the batch.
    
    # Practical approach: compute HNN loss on z_batch using the symplectic structure
    # and use the pair's second frame to create a pseudo z_{t+1}.
    # OR: just train on full trajectories sequentially.
    
    # Let me restructure to use trajectory-based batching for HNN loss.
    # For the AE loss, use random batch of pairs.
    # For HNN loss, sample a trajectory and use consecutive pairs.
    
    # Simplified: compute HNN loss using z from current pair and 
    # approximate dz/dt from the pair structure itself.
    # Since z = encode(frame_t, frame_{t+1}), and we want dz/dt,
    # we can use: the "velocity" information is partly in the pair.
    
    # Most practical: just compute HNN loss on z_batch with zero targets
    # NO - let's do it properly with trajectory sampling.
    
    # For this batch, compute HNN loss using the z values:
    # We'll sample consecutive pairs from the same trajectory
    # Actually, let's just use the batch as-is and compute a simplified HNN loss
    # where dz/dt is estimated from the pair structure.
    
    # The cleanest approach: for each sample in batch, we have pair (f_t, f_{t+1}).
    # z_t = encode(f_t, f_{t+1}). For z_{t+1}, we'd need (f_{t+1}, f_{t+2}).
    # Since we can't easily get that in a random batch, let's use trajectory-aware batching.
    
    # Let me just compute the HNN loss using z_t and approximate dz/dt = 0
    # No, that's wrong. Let me use a different approach:
    # Sample entire trajectory segments for HNN loss.
    
    # For efficiency, let's compute HNN loss on the full training set periodically
    # and use the current batch for AE loss.
    
    # Actually, simplest correct approach: 
    # The pair (f_t, f_{t+1}) encodes to z_t.
    # We can also encode (f_{t+1}, f_{t+1}) as a proxy for z_{t+1} - NO.
    
    # Let me just use the z values and compute HNN loss with the CC loss
    # providing the derivative signal. The HNN loss needs dz/dt targets.
    # From the pair, we know frame_t and frame_{t+1}.
    # If we encode frame_t alone (padded) and frame_{t+1} alone, we could get dz.
    # But encoder expects 1568-dim input.
    
    # FINAL APPROACH: Use trajectory-based sampling for HNN loss.
    # Sample a random trajectory, get all 99 pairs, encode them all,
    # compute finite differences on consecutive z's.
    
    # For this training step, let's do:
    # 1. AE loss on random batch
    # 2. HNN + CC loss on a random trajectory's consecutive pairs
    
    # HNN loss on a random trajectory
    traj_idx = np.random.randint(n_train)
    traj_pairs = train_input[traj_idx * 99:(traj_idx + 1) * 99]  # (99, 1568)
    z_traj = model.encoder(traj_pairs)  # (99, 2)
    z_t_traj = z_traj[:-1]  # (98, 2)
    z_tp1_traj = z_traj[1:]  # (98, 2)
    
    hnn_loss = model.compute_hnn_loss(z_t_traj, z_tp1_traj)
    cc_loss = model.compute_cc_loss(z_t_traj, z_tp1_traj)
    
    # Total loss
    total_loss = hnn_loss + ae_loss + lambda_cc * cc_loss
    
    total_loss.backward()
    optimizer.step()
    
    if step % 2000 == 0:
        print(f"Step {step}: total={total_loss.item():.6f}, hnn={hnn_loss.item():.6f}, ae={ae_loss.item():.6f}, cc={cc_loss.item():.6f}")

print("Training complete")

# ============================================================
# Step 9: Evaluate HNN test loss
# ============================================================
model.eval()
with torch.no_grad():
    # Process all test trajectories
    total_hnn_loss = 0.0
    total_points = 0
    
    for traj_idx in range(n_test):
        # Get all pairs for this test trajectory
        start_idx = traj_idx * 99
        end_idx = start_idx + 99
        traj_pairs = test_input[start_idx:end_idx]  # (99, 1568)
        
        # Encode all pairs
        z_traj = model.encoder(traj_pairs)  # (99, 2)
        
        # Consecutive z values
        z_t = z_traj[:-1]  # (98, 2)
        z_tp1 = z_traj[1:]  # (98, 2)
        
        # Finite difference targets (per-frame, no dt division)
        dz_dt = z_tp1 - z_t  # (98, 2)
        dzq_dt = dz_dt[:, 0]
        dzp_dt = dz_dt[:, 1]
        
        # Need gradients for HNN
        z_t_grad = z_t.detach().requires_grad_(True)
        H = model.hnn(z_t_grad)
        grad_H = torch.autograd.grad(H.sum(), z_t_grad, create_graph=False)[0]
        dH_dzq = grad_H[:, 0]
        dH_dzp = grad_H[:, 1]
        
        # HNN loss per point
        hnn_loss_points = (dH_dzp - dzq_dt)**2 + (dH_dzq + dzp_dt)**2
        total_hnn_loss += hnn_loss_points.sum().item()
        total_points += hnn_loss_points.shape[0]
    
    mean_hnn_test_loss = total_hnn_loss / total_points

print(f"Mean HNN test loss: {mean_hnn_test_loss}")
print(f"HNN test loss x 10^3: {mean_hnn_test_loss * 1000}")

# ============================================================
# Step 10: Write out candidate_result
# ============================================================
candidate_result = float(mean_hnn_test_loss * 1000)
print(f"candidate_result: {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))