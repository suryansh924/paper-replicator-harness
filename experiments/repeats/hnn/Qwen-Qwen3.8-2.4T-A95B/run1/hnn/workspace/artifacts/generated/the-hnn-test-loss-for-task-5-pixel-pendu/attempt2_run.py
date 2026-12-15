import numpy as np
import torch
import torch.nn as nn
import json
from scipy.ndimage import zoom

np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# Step 1: Simulate Pendulum-v0 and generate raw data
# ============================================================
g = 10.0
m = 1.0
l = 1.0
dt = 0.05
max_speed = 8.0

def simulate_pendulum(theta0, thetadot0, n_steps=100):
    thetas = np.zeros(n_steps)
    th = theta0
    thd = thetadot0
    for i in range(n_steps):
        thetas[i] = th
        thd_new = thd + (-g / l * np.sin(th)) * dt
        thd_new = np.clip(thd_new, -max_speed, max_speed)
        th = th + thd_new * dt
        thd = thd_new
    return thetas

n_traj = 200
n_frames = 100
max_theta = np.pi / 6

trajectories_angles = []
count = 0
while count < n_traj:
    theta0 = np.random.uniform(-max_theta * 0.8, max_theta * 0.8)
    thetadot0 = np.random.uniform(-0.5, 0.5)
    thetas = simulate_pendulum(theta0, thetadot0, n_frames)
    thetas_norm = np.arctan2(np.sin(thetas), np.cos(thetas))
    if np.max(np.abs(thetas_norm)) <= max_theta:
        trajectories_angles.append(thetas)
        count += 1

print(f"Generated {n_traj} valid trajectories")

# Render at small size (will resize to 28x28 anyway)
render_size = 56

def render_pendulum(theta, size=56):
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    arm_len = size * 0.35
    bx = cx + arm_len * np.sin(theta)
    by = cy + arm_len * np.cos(theta)
    # Draw arm
    n_pts = 30
    for i in range(n_pts + 1):
        t = i / n_pts
        px = int(cx + t * (bx - cx))
        py = int(cy + t * (by - cy))
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                ppx, ppy = px + dx, py + dy
                if 0 <= ppx < size and 0 <= ppy < size:
                    img[ppy, ppx] = [0.8, 0.8, 0.8]
    # Draw bob
    bob_r = 3
    for dx in range(-bob_r, bob_r + 1):
        for dy in range(-bob_r, bob_r + 1):
            if dx*dx + dy*dy <= bob_r*bob_r:
                ppx, ppy = int(bx) + dx, int(by) + dy
                if 0 <= ppx < size and 0 <= ppy < size:
                    img[ppy, ppx] = [1.0, 0.2, 0.2]
    return img

trajectories_frames = []
for traj_idx in range(n_traj):
    frames = np.zeros((n_frames, render_size, render_size, 3), dtype=np.float32)
    for t in range(n_frames):
        frames[t] = render_pendulum(trajectories_angles[traj_idx][t], size=render_size)
    trajectories_frames.append(frames)

print("Rendering complete")

# ============================================================
# Step 2: Preprocess frames to 28x28x1 and form consecutive pairs
# ============================================================
def preprocess_frame(img):
    h, w = img.shape[0], img.shape[1]
    crop = int(h * 0.1)
    img_cropped = img[crop:h-crop, crop:w-crop]
    gray = 0.299 * img_cropped[:,:,0] + 0.587 * img_cropped[:,:,1] + 0.114 * img_cropped[:,:,2]
    scale_h = 28.0 / gray.shape[0]
    scale_w = 28.0 / gray.shape[1]
    gray_resized = zoom(gray, (scale_h, scale_w), order=1)
    return gray_resized

all_frames_processed = np.zeros((n_traj, n_frames, 28, 28), dtype=np.float32)
for traj_idx in range(n_traj):
    for t in range(n_frames):
        all_frames_processed[traj_idx, t] = preprocess_frame(trajectories_frames[traj_idx][t])

print(f"Processed frames shape: {all_frames_processed.shape}")

# Form consecutive pairs: (28, 28, 2)
all_pairs = np.zeros((n_traj, 99, 28, 28, 2), dtype=np.float32)
for traj_idx in range(n_traj):
    all_pairs[traj_idx, :, :, :, 0] = all_frames_processed[traj_idx, :-1].transpose(1, 2, 0)
    all_pairs[traj_idx, :, :, :, 1] = all_frames_processed[traj_idx, 1:].transpose(1, 2, 0)

print(f"Pairs shape: {all_pairs.shape}")

# ============================================================
# Step 7: Perform the 80/20 train/test split over trajectories
# ============================================================
indices = np.random.permutation(n_traj)
n_train = 160
n_test = 40
train_indices = indices[:n_train]
test_indices = indices[n_train:]

train_pairs_traj = all_pairs[train_indices]  # (160, 99, 28, 28, 2)
test_pairs_traj = all_pairs[test_indices]    # (40, 99, 28, 28, 2)

# Flatten for easy batching
train_input = train_pairs_traj.reshape(-1, 1568)  # (15840, 1568)
test_input = test_pairs_traj.reshape(-1, 1568)    # (3960, 1568)

# Also store individual frames for AE reconstruction
train_frames_t = train_pairs_traj[:, :, :, :, 0].reshape(-1, 784)
test_frames_t = test_pairs_traj[:, :, :, :, 0].reshape(-1, 784)

print(f"Train: {train_input.shape}, Test: {test_input.shape}")

# ============================================================
# Step 4: Implement the autoencoder
# ============================================================
class ResidualFCBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        if in_dim != out_dim:
            self.residual = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.residual = nn.Identity()
    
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
        z_req = z.detach().requires_grad_(True)
        H = self.net(z_req)
        grad_H = torch.autograd.grad(H.sum(), z_req, create_graph=True)[0]
        dH_dzq = grad_H[:, 0]
        dH_dzp = grad_H[:, 1]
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
    
    def compute_hnn_loss(self, z_t, z_tp1):
        dz_dt = z_tp1 - z_t
        dzq_dt = dz_dt[:, 0]
        dzp_dt = dz_dt[:, 1]
        dH_dzq, dH_dzp = self.hnn.symplectic_gradient(z_t)
        loss = torch.mean((dH_dzp - dzq_dt)**2 + (dH_dzq + dzp_dt)**2)
        return loss
    
    def compute_ae_loss(self, x_frame, x_recon):
        return torch.mean((x_frame - x_recon)**2)
    
    def compute_cc_loss(self, z_t, z_tp1):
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

train_input_t = torch.FloatTensor(train_input)
train_frames_t_t = torch.FloatTensor(train_frames_t)
test_input_t = torch.FloatTensor(test_input)

n_train_samples = train_input_t.shape[0]
batch_size = 200
n_steps = 10000
lambda_cc = 1.0

print(f"Training: {n_train_samples} samples, batch={batch_size}, steps={n_steps}")

model.train()
for step in range(n_steps):
    batch_idx = np.random.choice(n_train_samples, size=batch_size, replace=False)
    x_batch = train_input_t[batch_idx]
    ft_batch = train_frames_t_t[batch_idx]
    
    optimizer.zero_grad()
    
    # Encode
    z_batch = model.encoder(x_batch)
    x_recon = model.decoder(z_batch)
    
    # AE loss
    ae_loss = model.compute_ae_loss(ft_batch, x_recon)
    
    # HNN + CC loss on a random trajectory
    traj_idx = np.random.randint(n_train)
    start = traj_idx * 99
    traj_pairs = train_input_t[start:start + 99]
    z_traj = model.encoder(traj_pairs)
    z_t_traj = z_traj[:-1]
    z_tp1_traj = z_traj[1:]
    
    hnn_loss = model.compute_hnn_loss(z_t_traj, z_tp1_traj)
    cc_loss = model.compute_cc_loss(z_t_traj, z_tp1_traj)
    
    total_loss = hnn_loss + ae_loss + lambda_cc * cc_loss
    total_loss.backward()
    optimizer.step()
    
    if step % 2000 == 0:
        print(f"Step {step}: total={total_loss.item():.6f}, hnn={hnn_loss.item():.6f}, ae={ae_loss.item():.6f}")

print("Training complete")

# ============================================================
# Step 9: Evaluate HNN test loss
# ============================================================
model.eval()
total_hnn_loss = 0.0
total_points = 0

with torch.no_grad():
    for traj_idx in range(n_test):
        start = traj_idx * 99
        traj_pairs = test_input_t[start:start + 99]
        z_traj = model.encoder(traj_pairs)
        z_t = z_traj[:-1]
        z_tp1 = z_traj[1:]
        
        dz_dt = z_tp1 - z_t
        dzq_dt = dz_dt[:, 0]
        dzp_dt = dz_dt[:, 1]
        
        # Need grad for HNN symplectic gradient
        z_t_grad = z_t.detach().requires_grad_(True)
        H = model.hnn(z_t_grad)
        grad_H = torch.autograd.grad(H.sum(), z_t_grad, create_graph=False)[0]
        dH_dzq = grad_H[:, 0]
        dH_dzp = grad_H[:, 1]
        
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