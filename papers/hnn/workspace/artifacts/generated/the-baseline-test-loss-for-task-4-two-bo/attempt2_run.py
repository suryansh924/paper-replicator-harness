import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Pipeline
# Masses m1 = m2 = g = 1
m1 = 1.0
m2 = 1.0
g = 1.0
mu = (m1 * m2) / (m1 + m2)

num_traj = 200
num_obs = 50
dt = 0.05

def two_body_derivatives(q1, q2, p1, p2):
    q_diff = q1 - q2
    r = np.linalg.norm(q_diff)
    r3 = r**3
    r4 = r**4
    
    dq1 = p1 / mu
    dq2 = p2 / mu
    dp1 = 2.0 * g * m1 * m2 * (q1 - q2) / r4
    dp2 = 2.0 * g * m1 * m2 * (q2 - q1) / r4
    return dq1, dq2, dp1, dp2

def rk4_step(q1, q2, p1, p2, dt):
    k1_q1, k1_q2, k1_p1, k1_p2 = two_body_derivatives(q1, q2, p1, p2)
    
    q1_2 = q1 + 0.5 * dt * k1_q1
    q2_2 = q2 + 0.5 * dt * k1_q2
    p1_2 = p1 + 0.5 * dt * k1_p1
    p2_2 = p2 + 0.5 * dt * k1_p2
    k2_q1, k2_q2, k2_p1, k2_p2 = two_body_derivatives(q1_2, q2_2, p1_2, p2_2)
    
    q1_3 = q1 + 0.5 * dt * k2_q1
    q2_3 = q2 + 0.5 * dt * k2_q2
    p1_3 = p1 + 0.5 * dt * k2_p1
    p2_3 = p2 + 0.5 * dt * k2_p2
    k3_q1, k3_q2, k3_p1, k3_p2 = two_body_derivatives(q1_3, q2_3, p1_3, p2_3)
    
    q1_4 = q1 + dt * k3_q1
    q2_4 = q2 + dt * k3_q2
    p1_4 = p1 + dt * k3_p1
    p2_4 = p2 + dt * k3_p2
    k4_q1, k4_q2, k4_p1, k4_p2 = two_body_derivatives(q1_4, q2_4, p1_4, p2_4)
    
    q1_next = q1 + (dt / 6.0) * (k1_q1 + 2*k2_q1 + 2*k3_q1 + k4_q1)
    q2_next = q2 + (dt / 6.0) * (k1_q2 + 2*k2_q2 + 2*k3_q2 + k4_q2)
    p1_next = p1 + (dt / 6.0) * (k1_p1 + 2*k2_p1 + 2*k3_p1 + k4_p1)
    p2_next = p2 + (dt / 6.0) * (k1_p2 + 2*k2_p2 + 2*k3_p2 + k4_p2)
    
    return q1_next, q2_next, p1_next, p2_next

trajectories = []
for i in range(num_traj):
    r0 = np.random.uniform(0.5, 1.5)
    q1 = np.array([-0.5 * r0, 0.0])
    q2 = np.array([0.5 * r0, 0.0])
    
    v_mag = 1.0 / r0
    p1 = mu * np.array([0.0, v_mag])
    p2 = mu * np.array([0.0, -v_mag])
    
    traj_q = []
    traj_p = []
    for step in range(num_obs):
        q_concat = np.concatenate([q1, q2])
        p_concat = np.concatenate([p1, p2])
        traj_q.append(q_concat)
        traj_p.append(p_concat)
        
        q1, q2, p1, p2 = rk4_step(q1, q2, p1, p2, dt)
        
    traj_q = np.array(traj_q)
    traj_p = np.array(traj_p)
    
    noise_std = np.sqrt(0.05)
    traj_q += np.random.normal(0, noise_std, traj_q.shape)
    traj_p += np.random.normal(0, noise_std, traj_p.shape)
    
    trajectories.append((traj_q, traj_p))

X_list = []
Y_list = []

for traj_q, traj_p in trajectories:
    for t in range(num_obs - 1):
        q_t = traj_q[t]
        p_t = traj_p[t]
        q1_t, q2_t = q_t[:2], q_t[2:]
        p1_t, p2_t = p_t[:2], p_t[2:]
        dq1, dq2, dp1, dp2 = two_body_derivatives(q1_t, q2_t, p1_t, p2_t)
        dq_dt = np.concatenate([dq1, dq2])
        dp_dt = np.concatenate([dp1, dp2])
        
        state = np.concatenate([q_t, p_t])
        deriv = np.concatenate([dq_dt, dp_dt])
        X_list.append(state)
        Y_list.append(deriv)

X = np.array(X_list, dtype=np.float32)
Y = np.array(Y_list, dtype=np.float32)

num_train_traj = 160
train_samples_per_traj = num_obs - 1
train_size = num_train_traj * train_samples_per_traj

X_train, Y_train = X[:train_size], Y[:train_size]
X_test, Y_test = X[train_size:], Y[train_size:]

class BaselineNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 8)
        )
        
    def forward(self, x):
        return self.net(x)

model = BaselineNN()

optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(Y_train))
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=200, shuffle=True, drop_last=False)

model.train()
step_count = 0
while step_count < 10000:
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        pred_y = model(batch_x)
        loss = criterion(pred_y, batch_y)
        loss.backward()
        optimizer.step()
        step_count += 1
        if step_count >= 10000:
            break

model.eval()
with torch.no_grad():
    X_test_tensor = torch.tensor(X_test)
    Y_test_tensor = torch.tensor(Y_test)
    pred_test = model(X_test_tensor)
    test_loss = torch.mean((pred_test - Y_test_tensor) ** 2).item()

candidate_result = float(test_loss * 1e9)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))