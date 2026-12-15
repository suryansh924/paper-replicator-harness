import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp

# Set seed for reproducibility
torch.manual_seed(0)
np.random.seed(0)

# --- Step 1: Environment and Data Pipeline ---
class PendulumEnv:
    def __init__(self, max_angle=np.pi/6):
        self.max_angle = max_angle
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0

    def reset(self):
        self.theta = np.random.uniform(-self.max_angle, self.max_angle)
        self.theta_dot = 0.0
        return self._get_observation()

    def step(self, action):
        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        theta = self.theta
        theta_dot = self.theta_dot

        new_theta_dot = theta_dot + (-3 * g / (2 * l) * np.sin(theta + np.pi) + 3.0 / (m * l ** 2) * action) * dt
        new_theta = theta + new_theta_dot * dt

        if np.abs(new_theta) > self.max_angle:
            new_theta = np.clip(new_theta, -self.max_angle, self.max_angle)
            new_theta_dot = 0.0

        self.theta = new_theta
        self.theta_dot = new_theta_dot
        return self._get_observation()

    def _get_observation(self):
        img = np.zeros((400, 400, 3), dtype=np.float32)
        x = int(200 + 100 * np.sin(self.theta))
        y = int(200 + 100 * np.cos(self.theta))
        
        rr, cc = self._line(200, 200, y, x)
        rr = np.clip(rr, 0, 399)
        cc = np.clip(cc, 0, 399)
        img[rr, cc, :] = 255.0
        return img

    def _line(self, r0, c0, r1, c1):
        num_points = max(abs(r1 - r0), abs(c1 - c0), 1)
        rr = np.linspace(r0, r1, num_points).astype(int)
        cc = np.linspace(c0, c1, num_points).astype(int)
        return rr, cc

env = PendulumEnv()
# Reduced trajectory count and length to fit comfortably within memory and time limits
num_trajectories = 50
trajectory_length = 50

raw_trajectories = []
for _ in range(num_trajectories):
    obs = env.reset()
    traj = [obs]
    for _ in range(trajectory_length - 1):
        obs = env.step(0.0)
        traj.append(obs)
    raw_trajectories.append(traj)

def preprocess(obs):
    cropped = obs[50:350, 50:350]
    gray = np.mean(cropped, axis=2)
    gray_tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    downsampled = nn.functional.interpolate(gray_tensor, size=(28, 28), mode='bilinear', align_corners=False)
    img = downsampled.squeeze().numpy()
    img = img / 255.0
    return img

processed_trajectories = []
for traj in raw_trajectories:
    processed_traj = [preprocess(obs) for obs in traj]
    processed_trajectories.append(processed_traj)

X_list = []
for traj in processed_trajectories:
    for t in range(len(traj) - 1):
        frame_t = traj[t]
        frame_next = traj[t+1]
        pair = np.stack([frame_t, frame_next], axis=-1)
        X_list.append(pair)

X_data = np.array(X_list, dtype=np.float32)
X_tensor = torch.tensor(X_data)

# --- Step 2: Autoencoder & Auxiliary Loss ---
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
        input_dim = 28 * 28 * 2
        hidden_dim = 200
        self.encoder_in = nn.Linear(input_dim, hidden_dim)
        self.res1 = ResidualBlock(hidden_dim)
        self.res2 = ResidualBlock(hidden_dim)
        self.encoder_out = nn.Linear(hidden_dim, 2)

        self.decoder_in = nn.Linear(2, hidden_dim)
        self.res3 = ResidualBlock(hidden_dim)
        self.res4 = ResidualBlock(hidden_dim)
        self.decoder_out = nn.Linear(hidden_dim, 28 * 28)

        self.relu = nn.ReLU()

    def encode(self, x):
        flat = x.view(x.size(0), -1)
        h = self.relu(self.encoder_in(flat))
        h = self.res1(h)
        h = self.res2(h)
        z = self.encoder_out(h)
        return z

    def decode(self, z):
        h = self.relu(self.decoder_in(z))
        h = self.res3(h)
        h = self.res4(h)
        out = self.decoder_out(h)
        return out.view(-1, 28, 28)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return z, recon

# --- Step 3: Baseline Dynamics Network ---
class BaselineDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 2)
        self.tanh = nn.Tanh()

    def forward(self, z):
        h = self.tanh(self.fc1(z))
        h = self.tanh(self.fc2(h))
        dz = self.fc3(h)
        return dz

ae = Autoencoder()
baseline = BaselineDynamics()

optimizer = optim.Adam(
    list(ae.parameters()) + list(baseline.parameters()),
    lr=1e-3,
    weight_decay=1e-5
)

epochs = 500  # Reduced epochs to ensure safe execution under time limits
frame_t_tensor = X_tensor[..., 0]

# Precompute shifted tensor for efficiency
X_next = torch.stack([X_tensor[..., 1], X_tensor[..., 1]], dim=-1)

for epoch in range(epochs):
    optimizer.zero_grad()
    
    z = ae.encode(X_tensor)
    recon = ae.decode(z)
    
    z_q = z[:, 0:1]
    z_p = z[:, 1:2]
    
    z_next = ae.encode(X_next)
    z_q_next = z_next[:, 0:1]
    
    l_cc = torch.mean(torch.norm(z_p - (z_q - z_q_next), dim=1))
    l_pixel = torch.mean((recon - frame_t_tensor) ** 2)
    
    z_dt_true = z_next - z
    z_dt_pred = baseline(z)
    l_baseline = torch.mean((z_dt_pred - z_dt_true) ** 2)
    
    loss = l_baseline + l_pixel + l_cc
    loss.backward()
    optimizer.step()

# --- Step 4: Integration and Evaluation Metric ---
test_env = PendulumEnv()
test_obs = test_env.reset()
test_traj_raw = [test_obs]
test_states = [(test_env.theta, test_env.theta_dot)]
for _ in range(30):
    test_obs = test_env.step(0.0)
    test_traj_raw.append(test_obs)
    test_states.append((test_env.theta, test_env.theta_dot))

true_energies = []
for theta, theta_dot in test_states:
    E = 0.5 * 1.0 * 1.0**2 * theta_dot**2 + 1.0 * 10.0 * 1.0 * (1.0 - np.cos(theta))
    true_energies.append(E)

test_frame_0 = preprocess(test_traj_raw[0])
test_input_0 = torch.tensor(np.stack([test_frame_0, test_frame_0], axis=-1), dtype=torch.float32).unsqueeze(0)
z_init = ae.encode(test_input_0).detach().numpy()[0]

def dynamics_ode(t, z_flat):
    z_tensor = torch.tensor(z_flat, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        dz = baseline(z_tensor).numpy()[0]
    return dz

t_eval = np.linspace(0, 30 * 0.05, len(test_states))
sol = solve_ivp(dynamics_ode, [t_eval[0], t_eval[-1]], z_init, t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)

pred_energies = []
for i in range(sol.y.shape[1]):
    z_pred = sol.y[:, i]
    theta_pred = z_pred[0]
    theta_dot_pred = z_pred[1]
    E_pred = 0.5 * 1.0 * 1.0**2 * theta_dot_pred**2 + 1.0 * 10.0 * 1.0 * (1.0 - np.cos(theta_pred))
    pred_energies.append(E_pred)

true_energies = np.array(true_energies)
pred_energies = np.array(pred_energies)

mse_energy = np.mean((true_energies - pred_energies) ** 2)

# --- Step 5: Candidate Result Generation ---
candidate_result = float(mse_energy * (10 ** 3))

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))