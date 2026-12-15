import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# --- Step 1: Data Generation Module ---
def two_body_ode(t, state):
    q1 = state[0:2]
    q2 = state[2:4]
    p1 = state[4:6]
    p2 = state[6:8]
    
    m1 = 1.0
    m2 = 1.0
    mu = 0.5
    g = 1.0
    
    q_diff = q1 - q2
    dist = np.linalg.norm(q_diff)
    
    p_cm = p1 + p2
    
    dq1_dt = p_cm / (m1 + m2) + p1 / mu
    dq2_dt = p_cm / (m1 + m2) + p2 / mu
    
    force = - g * m1 * m2 * q_diff / (dist**3 + 1e-8)
    
    dp1_dt = -force
    dp2_dt = force
    
    return np.concatenate([dq1_dt, dq2_dt, dp1_dt, dp2_dt])

num_trajectories = 1000
obs_per_trajectory = 50
t_span = (0, 5.0)
t_eval = np.linspace(t_span[0], t_span[1], obs_per_trajectory)

all_states = []

for i in range(num_trajectories):
    r = np.random.uniform(0.5, 1.5)
    theta = np.random.uniform(0, 2 * np.pi)
    q1 = np.array([0.5 * r * np.cos(theta), 0.5 * r * np.sin(theta)])
    q2 = np.array([-0.5 * r * np.cos(theta), -0.5 * r * np.sin(theta)])
    
    v_mag = np.sqrt(2.0 / r)
    v_dir = np.array([-np.sin(theta), np.cos(theta)])
    v_rel = v_mag * v_dir
    
    mu = 0.5
    p1 = mu * v_rel
    p2 = -mu * v_rel
    
    noise_std = np.sqrt(0.05)
    p1 += np.random.normal(0, noise_std, size=2)
    p2 += np.random.normal(0, noise_std, size=2)
    
    p_cm = p1 + p2
    p1 -= 0.5 * p_cm
    p2 -= 0.5 * p_cm
    
    y0 = np.concatenate([q1, q2, p1, p2])
    
    sol = scipy.integrate.solve_ivp(two_body_ode, t_span, y0, t_eval=t_eval, method='RK45')
    if sol.success and sol.y.shape[1] == obs_per_trajectory:
        all_states.append(sol.y.T)

all_states = np.array(all_states)
num_valid = all_states.shape[0]

train_size = int(0.8 * num_valid)
train_trajectories = all_states[:train_size]
train_data = train_trajectories.reshape(-1, 8)

# --- Step 2: HNN Architecture Module ---
class HNN(nn.Module):
    def __init__(self, state_dim=8):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 200)
        self.fc4 = nn.Linear(200, 1)
        self.act = nn.Tanh()
        
    def forward(self, x):
        out = self.act(self.fc1(x))
        out = self.act(self.fc2(out))
        out = self.act(self.fc3(out))
        out = self.fc4(out)
        return out

model = HNN(state_dim=8)

# --- Step 3: Gradient Loss Module ---
def hnn_loss(model, states):
    # states: tensor of shape (batch_size, 8)
    states = states.clone().detach().requires_grad_(True)
    H = model(states) # (batch_size, 1)
    
    grads = torch.autograd.grad(
        outputs=H,
        inputs=states,
        grad_outputs=torch.ones_like(H),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0] # (batch_size, 8)
    
    dq = grads[:, 0:4]
    dp = grads[:, 4:8]
    
    states_np = states.detach().cpu().numpy()
    true_derivs = np.array([two_body_ode(0, s) for s in states_np])
    true_dq = torch.tensor(true_derivs[:, 0:4], dtype=torch.float32)
    true_dp = torch.tensor(true_derivs[:, 4:8], dtype=torch.float32)
    
    term1 = dp - true_dq  # dH/dp - dq/dt
    term2 = dq + true_dp  # dH/dq + dp/dt
    
    loss = torch.sum(term1**2) + torch.sum(term2**2)
    loss = loss / states.shape[0]
    return loss

# --- Step 4: Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=1e-3)
batch_size = 200
total_steps = 10000

train_tensor = torch.tensor(train_data, dtype=torch.float32)
num_samples = train_tensor.shape[0]

model.train()
for step in range(total_steps):
    indices = np.random.choice(num_samples, batch_size, replace=False)
    batch_states = train_tensor[indices]
    
    optimizer.zero_grad()
    loss = hnn_loss(model, batch_states)
    loss.backward()
    optimizer.step()

# --- Step 5: Evaluation & Metric Extraction ---
model.eval()
with torch.no_grad():
    total_loss = 0.0
    eval_batch_size = 500
    for i in range(0, num_samples, eval_batch_size):
        b = train_tensor[i:i+eval_batch_size]
        # For eval, we can use torch.no_grad evaluation loss without create_graph
        states_eval = b.clone().detach().requires_grad_(True)
        H_eval = model(states_eval)
        grads_eval = torch.autograd.grad(
            outputs=H_eval,
            inputs=states_eval,
            grad_outputs=torch.ones_like(H_eval),
            create_graph=False,
            retain_graph=False,
            only_inputs=True
        )[0]
        dq_e = grads_eval[:, 0:4]
        dp_e = grads_eval[:, 4:8]
        states_np = states_eval.detach().cpu().numpy()
        true_derivs = np.array([two_body_ode(0, s) for s in states_np])
        true_dq = torch.tensor(true_derivs[:, 0:4], dtype=torch.float32)
        true_dp = torch.tensor(true_derivs[:, 4:8], dtype=torch.float32)
        term1 = dp_e - true_dq
        term2 = dq_e + true_dp
        loss_val = (torch.sum(term1**2) + torch.sum(term2**2)) / states_eval.shape[0]
        total_loss += loss_val.item() * b.shape[0]
    final_train_loss = total_loss / num_samples

candidate_result = float(final_train_loss * (10**9))

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))