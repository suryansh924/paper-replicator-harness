import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Data Generation Module
# System: H = 1/2 k q^2 + p^2 / 2m, k = 1, m = 1
# Initial coordinates (q_0, p_0) sampled such that total energies H are in [0.2, 1]
# For mass-spring: H = 1/2 q^2 + 1/2 p^2 = r^2 / 2 where r is radius in phase space.
# So energy H in [0.2, 1] means r = sqrt(2H) in [sqrt(0.4), sqrt(2)] approx [0.632, 1.414].

def sample_initial_states(num_trajectories):
    # H ~ Uniform(0.2, 1)
    H = np.random.uniform(0.2, 1.0, num_trajectories)
    r = np.sqrt(2.0 * H)
    theta = np.random.uniform(0, 2 * np.pi, num_trajectories)
    q0 = r * np.cos(theta)
    p0 = r * np.sin(theta)
    return q0, p0

def simulate_trajectory(q0, p0, t_eval):
    # Exact solution for mass-spring:
    # q(t) = q0 * cos(t) + p0 * sin(t)
    # p(t) = p0 * cos(t) - q0 * sin(t)
    # dq/dt = p
    # dp/dt = -q
    q = q0 * np.cos(t_eval) + p0 * np.sin(t_eval)
    p = p0 * np.cos(t_eval) - q0 * np.sin(t_eval)
    dq_dt = p
    dp_dt = -q
    return q, p, dq_dt, dp_dt

def generate_dataset(num_traj, num_obs):
    t_eval = np.linspace(0, 2 * np.pi, num_obs) # 30 observations over a period (or similar time span)
    q0, p0 = sample_initial_states(num_traj)
    
    all_states = []
    all_derivatives = []
    
    sigma = np.sqrt(0.1)
    
    for i in range(num_traj):
        q, p, dq_dt, dp_dt = simulate_trajectory(q0[i], p0[i], t_eval)
        # Add Gaussian noise with variance 0.1 (std = sqrt(0.1))
        q_noisy = q + np.random.normal(0, sigma, size=q.shape)
        p_noisy = p + np.random.normal(0, sigma, size=p.shape)
        
        # States: (q, p) concatenated
        states = np.stack([q_noisy, p_noisy], axis=-1) # shape (30, 2)
        derivatives = np.stack([dq_dt, dp_dt], axis=-1) # shape (30, 2)
        
        all_states.append(states)
        all_derivatives.append(derivatives)
        
    all_states = np.concatenate(all_states, axis=0) # (num_traj * num_obs, 2)
    all_derivatives = np.concatenate(all_derivatives, axis=0) # (num_traj * num_obs, 2)
    
    return all_states, all_derivatives

# Generate train and test sets (25 trajectories each, 30 observations each)
train_states, train_derivs = generate_dataset(25, 30)
test_states, test_derivs = generate_dataset(25, 30)

# Step 2: HNN Architecture Module
class HNN(nn.Module):
    def __init__(self):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # x is (q, p)
        out = self.tanh(self.fc1(x))
        out = self.tanh(self.fc2(out))
        H = self.fc3(out)
        return H

# Step 3: Training Procedure
model = HNN()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

X_train = torch.tensor(train_states, dtype=torch.float32, requires_grad=True)
y_train = torch.tensor(train_derivs, dtype=torch.float32)

# Full-batch training over trajectories/observations for 2000 steps
num_steps = 2000
for step in range(num_steps):
    optimizer.zero_grad()
    
    # Forward pass to get H
    # X_train requires grad for input gradients
    if not X_train.requires_grad:
        X_train.requires_grad_(True)
        
    H = model(X_train) # shape (N, 1)
    
    # Compute gradients dH/dx where x = [q, p]
    # grad_outputsones_like(H)
    grads = torch.autograd.grad(H, X_train, grad_outputs=torch.ones_like(H), create_graph=True)[0]
    
    dq_H = grads[:, 0:1] # dH / dq
    dp_H = grads[:, 1:2] # dH / dp
    
    # Hamiltonian equations of motion:
    # dq/dt = dH/dp
    # dp/dt = -dH/dq
    # Loss function (Equation 3):
    # L_HNN = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    # Note: dq/dt is target for dH/dp? Let's check Eq 3 in spec:
    # L_HNN = || \partial H_\theta / \partial p - \partial q / \partial t ||_2^2 + || \partial H_\theta / \partial q + \partial p / \partial t ||_2^2
    # Wait, let's verify standard HNN loss:
    # dq/dt = dH/dp => dH/dp - dq/dt = 0
    # dp/dt = -dH/dq => dH/dq + dp/dt = 0
    # So grads are: dp_H is dH/dp, dq_H is dH/dq.
    
    target_dq_dt = y_train[:, 0:1]
    target_dp_dt = y_train[:, 1:2]
    
    loss = torch.mean((dp_H - target_dq_dt)**2) + torch.mean((dq_H + target_dp_dt)**2)
    
    loss.backward()
    optimizer.step()

# Step 4: Evaluation & Energy Metric Calculation
# Integrate the trained model starting from a random test point using RK4 (solve_ivp) with tolerance 10^-9
# We pick a random test trajectory starting point (q0, p0) from the test set or sample a new one.
# Spec says: "starting from a random test point using the fourth-order Runge-Kutta integrator (scipy.integrate.solve_ivp) with error tolerance set to 10^-9."
# Let's sample initial state from test set or generate one with H in [0.2, 1].

test_q0, test_p0 = sample_initial_states(1)
q0_val = test_q0[0]
p0_val = test_p0[0]

t_span = (0, 2 * np.pi)
t_eval_eval = np.linspace(0, 2 * np.pi, 30)

def hnn_dynamics(t, y):
    # y = [q, p]
    model.eval()
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
    y_tensor.requires_grad_(True)
    H = model(y_tensor)
    grad = torch.autograd.grad(H, y_tensor)[0].detach().numpy()[0]
    dq_dt = grad[1]    # dH/dp
    dp_dt = -grad[0]   # -dH/dq
    return [dq_dt, dp_dt]

sol = scipy.integrate.solve_ivp(
    hnn_dynamics, 
    t_span, 
    [q0_val, p0_val], 
    t_eval=t_eval_eval, 
    method='RK45', 
    rtol=1e-9, 
    atol=1e-9
)

q_pred = sol.y[0]
p_pred = sol.y[1]

# True total energies over integrated trajectory
# H_true = 1/2 q^2 + 1/2 p^2 (since k=1, m=1)
q_true, p_true, _, _ = simulate_trajectory(q0_val, p0_val, sol.t)
H_true = 0.5 * q_true**2 + 0.5 * p_true**2

# Predicted total energies
model.eval()
with torch.no_grad():
    states_pred = torch.tensor(np.stack([q_pred, p_pred], axis=-1), dtype=torch.float32)
    H_pred = model(states_pred).squeeze().numpy()

# Compute MSE between true total energies and predicted total energies over the integrated trajectory
mse = np.mean((H_true - H_pred)**2)

# Multiply by 10^3
candidate_result = float(mse * 1e3)

# Step 5: Candidate Result Generation
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))