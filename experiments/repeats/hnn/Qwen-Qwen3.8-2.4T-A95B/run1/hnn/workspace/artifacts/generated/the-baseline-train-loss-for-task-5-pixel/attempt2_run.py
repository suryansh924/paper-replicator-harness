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
# Dynamics: thddot = -3*g/(2*l) * sin(th) + 3/(m*l^2)*u
# With u=0: thddot = -3*g/(2*l) * sin(th)

dt = 0.05
g = 10.0
m = 1.0
l = 1.0

num_trajectories = 200
frames_per_traj = 100
max_displacement = np.pi / 6.0

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def render_pendulum(theta, size=400):
    """Render pendulum as 400x400x3 image."""
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:, :, :] = 50.0  # dark gray background
    
    cx, cy = size // 2, size // 2
    arm_length = size * 0.35
    # theta measured from downward vertical
    ex = cx + arm_length * np.sin(theta)
    ey = cy + arm_length * np.cos(theta)
    
    # Draw arm as thick line
    num_points = 100
    thickness = 4
    for i in range(num_points + 1):
        t = i / num_points
        px = int(cx + t * (ex - cx))
        py = int(cy + t * (ey - cy))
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
    crop_size = 200
    start = (size - crop_size) // 2
    cropped = img[start:start+crop_size, start:start+crop_size, :]
    
    # Desaturate (grayscale)
    gray = 0.299 * cropped[:, :, 0] + 0.587 * cropped[:, :, 1] + 0.114 * cropped[:, :, 2]
    
    # Downsample to 28x28 using block averaging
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
    theta = np.random.uniform(-max_displacement, max_displacement)
    theta_dot = np.random.uniform(-1.0, 1.0)
    
    frames = []
    for step in range(frames_per_traj):
        img = render_pendulum(theta)
        processed = crop_desaturate_downsample(img)
        frames.append(processed)
        
        # Dynamics with zero torque
        theta_ddot = -(3.0 * g / (2.0 * l)) * np.sin(theta)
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

# Flatten for network input: 28*28*2 = 1568
train_flat = train_pairs.reshape(-1, 1568).astype(np.float32)
test_flat = test_pairs.reshape(-1, 1568).astype(np.float32)

# Step 2: Build Autoencoder
print("Building autoencoder...")

class ResidualFCBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU()
        if in_dim != out_dim:
            self.residual = nn.Linear(in_dim, out_dim)
        else:
            self.residual = None
    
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

# Step 4: Finite-difference targets computed during training
# dz/dt = (z_{t+1} - z_t) / dt where dt = 0.05

# Step 5 & 6: Joint training
print("Training...")

train_tensor = torch.FloatTensor(train_flat)

all_params = list(encoder.parameters()) + list(decoder.parameters()) + list(dynamics.parameters())
optimizer = optim.Adam(all_params, lr=1e-3, weight_decay=1e-5)

batch_size = 200
num_steps = 10000
n_train = train_tensor.shape[0]

for step in range(num_steps):
    indices = torch.randint(0, n_train, (batch_size,))
    batch = train_tensor[indices]  # (batch_size, 1568)
    
    # The input is 28x28x2 flattened to 1568
    # frame_t is the first 784 values (28*28), frame_tp1 is the next 784
    frame_t = batch[:, :784]
    frame_tp1 = batch[:, 784:]
    
    # Encode both frames individually (each is 784-dim)
    # But encoder expects 1568-dim input... 
    # Actually, the encoder takes the full 1568-dim concatenated input
    # and produces z. For finite differences, we need z_t and z_{t+1}.
    # z_t = encoder(x_t) where x_t is the 28x28x1 frame
    # But the encoder input dim is 1568 (28x28x2)...
    # 
    # Re-reading the spec: The input tensor has shape batch x 28 x 28 x 2.
    # The encoder maps 1568 -> 2. So the encoder takes the concatenated pair.
    # But for finite differences, we need z_t and z_{t+1} separately.
    # 
    # The spec says: "For each consecutive pair of frames (x_t, x_{t+1}), 
    # encode both through the autoencoder to get z_t and z_{t+1}."
    # This means we encode each frame separately. But the encoder input is 1568...
    # 
    # Actually, re-reading more carefully: the autoencoder reconstructs the 
    # 28x28x2 input (both frames). The latent z encodes the pair.
    # For finite differences, we need z at time t and z at time t+1.
    # z_t comes from encoding (frame_t, frame_{t+1}) and z_{t+1} from (frame_{t+1}, frame_{t+2}).
    # 
    # But the spec says: "encode both through the autoencoder to get z_t and z_{t+1}"
    # This suggests encoding frame_t and frame_{t+1} separately.
    # 
    # Let me re-read: The input is 28x28x2 (two consecutive frames).
    # The encoder maps this to z (2-dim).
    # For finite differences: z_t = encoder(x_t, x_{t+1}), z_{t+1} = encoder(x_{t+1}, x_{t+2})
    # dz/dt = (z_{t+1} - z_t) / dt
    #
    # But we only have pairs (x_t, x_{t+1}). We don't have x_{t+2} for each sample.
    # 
    # Alternative interpretation: The encoder encodes the full 1568-dim input to get z.
    # The finite difference is between z values of consecutive pairs in a trajectory.
    # pair_i = (frame_i, frame_{i+1}) -> z_i
    # pair_{i+1} = (frame_{i+1}, frame_{i+2}) -> z_{i+1}
    # dz/dt for pair_i = (z_{i+1} - z_i) / dt
    #
    # This requires knowing which pairs are consecutive in a trajectory.
    # Let's implement this properly.
    
    # For the batch, encode the full 1568-dim input
    z = encoder(batch)  # (batch_size, 2)
    
    # For finite difference targets, we need consecutive z values
    # Since we're sampling random indices, we can't easily get consecutive pairs
    # Instead, let's encode frame_t and frame_tp1 separately
    # But encoder expects 1568-dim input...
    # 
    # Let me reconsider the architecture. The encoder takes 1568-dim input.
    # The 1568 = 28*28*2 represents two frames concatenated.
    # z = encoder(concat(frame_t, frame_{t+1}))
    # 
    # For finite differences, we need z at consecutive time steps.
    # z_t = encoder(concat(frame_t, frame_{t+1}))
    # z_{t+1} = encoder(concat(frame_{t+1}, frame_{t+2}))
    # 
    # Since we sample random pairs, we don't have frame_{t+2}.
    # 
    # Alternative: encode each frame separately with a 784->2 encoder?
    # No, the spec says input dim is 1568.
    #
    # Let me re-read the spec more carefully:
    # "For each consecutive pair of frames (x_t, x_{t+1}), encode both through 
    # the autoencoder to get z_t and z_{t+1}."
    # 
    # This says encode x_t and x_{t+1} separately. But the encoder input is 1568...
    # Unless the encoder actually takes 784-dim input (single frame) and the 
    # 1568-dim is just for the AE reconstruction.
    #
    # Wait, re-reading: "Input dimension: 28×28×2 = 1568 (flattened). Output dimension: 1568."
    # The autoencoder input/output is 1568. But for encoding individual frames for 
    # finite differences, maybe we encode each 784-dim frame separately?
    #
    # Actually, I think the correct interpretation is:
    # - The autoencoder encodes the 1568-dim concatenated pair to a 2-dim latent
    # - For finite differences, we look at consecutive pairs in a trajectory
    # - pair at index i in trajectory: (frame_i, frame_{i+1}) -> z_i
    # - pair at index i+1: (frame_{i+1}, frame_{i+2}) -> z_{i+1}
    # - target: (z_{i+1} - z_i) / dt
    #
    # For training, we need to sample consecutive pairs from the same trajectory.
    # Let's restructure: sample a trajectory and a time index, get two consecutive pairs.
    
    # Actually, let me just use the simpler approach: encode the full pair to get z,
    # and for the finite difference, we need the next pair's z.
    # Since we're sampling randomly, let's just use the pair structure:
    # The input is (frame_t, frame_{t+1}). We encode this to get z_t.
    # For the target, we need z_{t+1} which would come from (frame_{t+1}, frame_{t+2}).
    # We don't have frame_{t+2} in our batch.
    #
    # Simplest fix: encode frame_t (784-dim) and frame_{t+1} (784-dim) separately
    # using a modified approach. But the encoder expects 1568...
    #
    # Let me just pad: encode (frame_t, frame_t) and (frame_{t+1}, frame_{t+1})?
    # No, that changes the semantics.
    #
    # Better approach: The encoder takes the 1568-dim concatenated input.
    # z = encoder([frame_t; frame_{t+1}])
    # For finite difference, we compute z for consecutive pairs in the trajectory.
    # Let's precompute all z values and their finite difference targets.
    # But z changes during training...
    #
    # OK, the cleanest approach for random batching:
    # Sample indices such that we get consecutive pairs from the same trajectory.
    # For index i in [0, 15840-2], if i and i+1 are in the same trajectory,
    # then pair_i and pair_{i+1} are consecutive.
    # pair_i = (frame_i, frame_{i+1}), pair_{i+1} = (frame_{i+1}, frame_{i+2})
    
    # Let's sample starting indices and get consecutive pairs
    # Each trajectory has 99 pairs. Consecutive pairs within a trajectory: indices 0..97
    # (pair j and pair j+1 for j in 0..97)
    
    # Sample random (traj, time) where time in [0, 97]
    traj_indices = torch.randint(0, 160, (batch_size,))
    time_indices = torch.randint(0, 98, (batch_size,))  # 0 to 97 inclusive
    
    # Global index for pair (traj, time): traj * 99 + time
    idx1 = traj_indices * 99 + time_indices
    idx2 = traj_indices * 99 + time_indices + 1
    
    pair1 = train_tensor[idx1]  # (batch_size, 1568) - (frame_t, frame_{t+1})
    pair2 = train_tensor[idx2]  # (batch_size, 1568) - (frame_{t+1}, frame_{t+2})
    
    z1 = encoder(pair1)  # (batch_size, 2)
    z2 = encoder(pair2)  # (batch_size, 2)
    
    # Finite difference target
    dz_dt_target = (z2 - z1) / dt  # dt = 0.05
    
    # Baseline dynamics prediction
    dz_dt_pred = dynamics(z1)
    
    # Loss 1: Baseline dynamics loss (MSE)
    L_baseline = torch.mean(torch.sum((dz_dt_pred - dz_dt_target) ** 2, dim=1))
    
    # Loss 2: Autoencoder reconstruction loss
    x_recon = decoder(z1)
    L_AE = torch.mean(torch.sum((pair1 - x_recon) ** 2, dim=1))
    
    # Loss 3: Canonical coordinate loss (Equation 7)
    # L_CC = || z_t^p - (z_t^q - z_{t+1}^q) ||^2
    z1_q = z1[:, 0:1]
    z1_p = z1[:, 1:2]
    z2_q = z2[:, 0:1]
    L_CC = torch.mean((z1_p - (z1_q - z2_q)) ** 2)
    
    # Total loss
    total_loss = L_baseline + L_AE + L_CC
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    if (step + 1) % 2000 == 0:
        print(f"  Step {step+1}/{num_steps}, Loss: {total_loss.item():.6f}, "
              f"Dynamics: {L_baseline.item():.6f}, AE: {L_AE.item():.6f}, CC: {L_CC.item():.6f}")

# Step 7: Evaluate baseline dynamics L2 loss on training set
print("Evaluating...")
encoder.eval()
dynamics.eval()

with torch.no_grad():
    total_mse = 0.0
    count = 0
    # For evaluation, go through all consecutive pair-pairs in training trajectories
    for traj in range(160):
        for t in range(98):  # 0 to 97, giving pairs (t, t+1) and (t+1, t+2)
            idx1 = traj * 99 + t
            idx2 = traj * 99 + t + 1
            
            pair1 = train_tensor[idx1:idx1+1]
            pair2 = train_tensor[idx2:idx2+1]
            
            z1 = encoder(pair1)
            z2 = encoder(pair2)
            
            dz_dt_target = (z2 - z1) / dt
            dz_dt_pred = dynamics(z1)
            
            mse = torch.sum((dz_dt_pred - dz_dt_target) ** 2, dim=1)
            total_mse += mse.item()
            count += 1
    
    L_train = total_mse / count

print(f"L_train (raw): {L_train}")
print(f"L_train * 10^3: {L_train * 1000}")
print(f"Number of eval samples: {count}")

# Step 8: Write result
candidate_result = float(L_train * 1000.0)
print(f"candidate_result: {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))