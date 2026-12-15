import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import json

np.random.seed(42)
torch.manual_seed(42)

# Step 1: Generate pendulum data (simulate Pendulum-v0 dynamics without gym)
dt = 0.05
g = 10.0
m = 1.0
l = 1.0
max_angle = np.pi / 6.0

num_trajectories = 200
num_frames = 100

trajectories = []

for traj_idx in range(num_trajectories):
    theta = np.random.uniform(-max_angle, max_angle)
    theta_dot = np.random.uniform(-1.0, 1.0)
    
    frames = np.zeros((num_frames, 28, 28), dtype=np.float32)
    
    for t in range(num_frames):
        img = np.zeros((28, 28), dtype=np.float32)
        cx, cy = 14, 14
        arm_len = 10
        end_x = cx + arm_len * np.sin(theta)
        end_y = cy + arm_len * np.cos(theta)
        
        num_pts = 30
        for i in range(num_pts + 1):
            frac = i / num_pts
            px = int(round(cx + frac * (end_x - cx)))
            py = int(round(cy + frac * (end_y - cy)))
            if 0 <= px < 28 and 0 <= py < 28:
                img[py, px] = 1.0
        
        frames[t] = img
        
        u = 0.0
        newthdot = theta_dot + (-3*g/(2*l) * np.sin(theta) + 3./(m*l**2)*u) * dt
        newthdot = np.clip(newthdot, -8, 8)
        newth = theta + newthdot * dt
        
        theta = newth
        theta_dot = newthdot
    
    trajectories.append(frames)

# Step 2: Preprocess - create concatenated frames (28x28x2)
all_inputs = []
all_next_inputs = []
all_targets_single_frame = []

for traj in trajectories:
    for t in range(num_frames - 2):
        concat_t = np.concatenate([traj[t].flatten(), traj[t+1].flatten()])
        concat_t1 = np.concatenate([traj[t+1].flatten(), traj[t+2].flatten()])
        all_inputs.append(concat_t)
        all_next_inputs.append(concat_t1)
        all_targets_single_frame.append(traj[t].flatten())

all_inputs = np.array(all_inputs, dtype=np.float32)
all_next_inputs = np.array(all_next_inputs, dtype=np.float32)
all_targets_single_frame = np.array(all_targets_single_frame, dtype=np.float32)

# Step 3: Split into train/test (80/20 over trajectories)
num_train_traj = 160
samples_per_traj = num_frames - 2

train_end = num_train_traj * samples_per_traj

train_inputs = torch.tensor(all_inputs[:train_end], dtype=torch.float32)
train_next_inputs = torch.tensor(all_next_inputs[:train_end], dtype=torch.float32)
train_targets = torch.tensor(all_targets_single_frame[:train_end], dtype=torch.float32)
test_inputs = torch.tensor(all_inputs[train_end:], dtype=torch.float32)
test_next_inputs = torch.tensor(all_next_inputs[train_end:], dtype=torch.float32)
test_targets = torch.tensor(all_targets_single_frame[train_end:], dtype=torch.float32)

# Step 4: Build autoencoder
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        return x + self.relu(self.fc(x))

class Encoder(nn.Module):
    def __init__(self, input_dim=1568, hidden_dim=200, latent_dim=2):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.relu_in = nn.ReLU()
        self.block1 = ResidualBlock(hidden_dim)
        self.block2 = ResidualBlock(hidden_dim)
        self.block3 = ResidualBlock(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        x = self.relu_in(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.fc_out(x)
        return x

class Decoder(nn.Module):
    def __init__(self, latent_dim=2, hidden_dim=200, output_dim=784):
        super().__init__()
        self.fc_in = nn.Linear(latent_dim, hidden_dim)
        self.relu_in = nn.ReLU()
        self.block1 = ResidualBlock(hidden_dim)
        self.block2 = ResidualBlock(hidden_dim)
        self.block3 = ResidualBlock(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.relu_in(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.fc_out(x)
        return x

# Step 5: Build baseline dynamics network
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
baseline = BaselineDynamics()

# Step 6: Define combined loss
def compute_loss(inputs, next_inputs, recon_targets):
    z_t = encoder(inputs)
    z_t1 = encoder(next_inputs)
    
    recon = decoder(z_t)
    recon_loss = torch.mean((recon - recon_targets) ** 2)
    
    target_dzdt = (z_t1 - z_t) / dt
    pred_dzdt = baseline(z_t)
    dynamics_loss = torch.mean((pred_dzdt - target_dzdt) ** 2)
    
    z_q_t = z_t[:, 0]
    z_p_t = z_t[:, 1]
    z_q_t1 = z_t1[:, 0]
    cc_loss = torch.mean((z_p_t - (z_q_t - z_q_t1)) ** 2)
    
    total_loss = dynamics_loss + recon_loss + cc_loss
    return total_loss, dynamics_loss

# Step 7: Train
optimizer = optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()) + list(baseline.parameters()),
    lr=1e-3,
    weight_decay=1e-5
)

batch_size = 200
num_steps = 10000
n_train = train_inputs.shape[0]

encoder.train()
decoder.train()
baseline.train()

for step in range(num_steps):
    idx = torch.randint(0, n_train, (batch_size,))
    batch_inputs = train_inputs[idx]
    batch_next_inputs = train_next_inputs[idx]
    batch_targets = train_targets[idx]
    
    optimizer.zero_grad()
    total_loss, dyn_loss = compute_loss(batch_inputs, batch_next_inputs, batch_targets)
    total_loss.backward()
    optimizer.step()
    
    if step % 2000 == 0:
        print(f"Step {step}, Total: {total_loss.item():.6f}, Dyn: {dyn_loss.item():.6f}")

# Step 8: Evaluate test loss
encoder.eval()
decoder.eval()
baseline.eval()

with torch.no_grad():
    n_test = test_inputs.shape[0]
    total_dynamics_loss = 0.0
    eval_batch_size = 2000
    
    for i in range(0, n_test, eval_batch_size):
        batch_inputs = test_inputs[i:i+eval_batch_size]
        batch_next_inputs = test_next_inputs[i:i+eval_batch_size]
        
        z_t = encoder(batch_inputs)
        z_t1 = encoder(batch_next_inputs)
        
        target_dzdt = (z_t1 - z_t) / dt
        pred_dzdt = baseline(z_t)
        
        dynamics_loss = torch.mean((pred_dzdt - target_dzdt) ** 2)
        total_dynamics_loss += dynamics_loss.item() * batch_inputs.shape[0]
    
    avg_test_loss = total_dynamics_loss / n_test

# Step 9: Write result
candidate_result = float(avg_test_loss * 1000.0)
print(f"Baseline test loss * 10^3 = {candidate_result}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))