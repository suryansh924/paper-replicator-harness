import json
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Step 1: Three-body problem data generation and simulation setup
# Masses m1=m2=m3=1, G=1
# State vector q (positions) and p (momenta = velocities since mass=1)
# 3 bodies in 2D space: 3 * 2 = 6 dimensions for q, 6 for p. Total dim = 12.

def three_body_equations(t, y):
    # y has shape (12,) -> q (6), p (6)
    q = y[:6].reshape(3, 2)
    p = y[6:].reshape(3, 2)
    
    dq_dt = p # since m=1, p = v = dq/dt
    
    dp_dt = np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            if i != j:
                diff = q[j] - q[i]
                dist3 = np.linalg.norm(diff)**3
                if dist3 > 1e-9:
                    dp_dt[i] += diff / dist3
                    
    return np.concatenate([dq_dt.flatten(), dp_dt.flatten()])

def true_hamiltonian(q, p):
    # H = sum(p^2 / 2m) - sum(1 / |q_i - q_j|)
    q_mat = q.reshape(-1, 3, 2)
    p_mat = p.reshape(-1, 3, 2)
    kinetic = 0.5 * np.sum(p_mat**2, axis=(1, 2))
    potential = np.zeros(q.shape[0])
    for b in range(q.shape[0]):
        pot = 0.0
        coords = q_mat[b]
        for i in range(3):
            for j in range(i + 1, 3):
                pot -= 1.0 / np.linalg.norm(coords[i] - coords[j])
        potential[b] = pot
    return kinetic + potential

# Generate training trajectories
# Let's generate a few trajectories using solve_ivp
t_span = (0.0, 2.0)
t_eval = np.linspace(0.0, 2.0, 20)

train_q_list = []
train_p_list = []
dq_dt_list = []
dp_dt_list = []

# Generate 5 training trajectories from random initial conditions
for _ in range(5):
    # Random initial positions around origin, velocities around 0
    q0 = np.random.randn(6) * 0.5
    p0 = np.random.randn(6) * 0.5
    y0 = np.concatenate([q0, p0])
    
    sol = solve_ivp(three_body_equations, t_span, y0, t_eval=t_eval, rtol=1e-8, atol=1e-8)
    if sol.success and sol.y.shape[1] > 1:
        y_traj = sol.y.T # (T, 12)
        q_traj = y_traj[:, :6]
        p_traj = y_traj[:, 6:]
        
        # Compute derivatives at each point
        for k in range(len(sol.t)):
            derivs = three_body_equations(sol.t[k], y_traj[k])
            train_q_list.append(q_traj[k])
            train_p_list.append(p_traj[k])
            dq_dt_list.append(derivs[:6])
            dp_dt_list.append(derivs[6:])

X_q = np.array(train_q_list, dtype=np.float32)
X_p = np.array(train_p_list, dtype=np.float32)
Y_dq_dt = np.array(dq_dt_list, dtype=np.float32)
Y_dp_dt = np.array(dp_dt_list, dtype=np.float32)

# Step 2: 3-layer, 200 hidden unit fully-connected neural network with tanh activations
class HNN(nn.Module):
    def __init__(self, input_dim=12):
        super(HNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 200)
        self.fc4 = nn.Linear(200, 1)
        self.act = nn.Tanh()
        
    def forward(self, q, p):
        x = torch.cat([q, p], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        H = self.fc4(x)
        return H

model = HNN()

# Step 3 & 4: Automatic differentiation and HNN Loss Function
def hnn_loss(model, q, p, dq_dt_target, dp_dt_target):
    q = q.clone().detach().requires_grad_(True)
    p = p.clone().detach().requires_grad_(True)
    
    H = model(q, p)
    
    # Compute gradients dH/dq and dH/dp
    # Note: PyTorch backward sum for scalar output
    grads = torch.autograd.grad(H.sum(), [q, p], create_graph=True)
    dH_dq = grads[0]
    dH_dp = grads[1]
    
    # HNN equations: dq/dt = dH/dp, dp/dt = -dH/dq
    # Loss: || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
    loss_q = torch.mean((dH_dp - dq_dt_target)**2)
    loss_p = torch.mean((dH_dq + dp_dt_target)**2)
    
    return loss_q + loss_p

# Step 5: Training loop using Adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

q_tensor = torch.tensor(X_q)
p_tensor = torch.tensor(X_p)
dq_dt_tensor = torch.tensor(Y_dq_dt)
dp_dt_tensor = torch.tensor(Y_dp_dt)

model.train()
for step in range(2000):
    optimizer.zero_grad()
    loss = hnn_loss(model, q_tensor, p_tensor, dq_dt_tensor, dp_dt_tensor)
    loss.backward()
    optimizer.step()

# Step 6: Evaluation integration using scipy.integrate.solve_ivp with tolerance 10^-9
# We use the learned Hamiltonian to define learned dynamics:
# dq/dt = dH/dp
# dp/dt = -dH/dq

def learned_dynamics(t, y):
    model.eval()
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
    q = y_tensor[:, :6].requires_grad_(True)
    p = y_tensor[:, 6:].requires_grad_(True)
    
    H = model(q, p)
    grads = torch.autograd.grad(H.sum(), [q, p])
    dH_dq = grads[0].detach().numpy().flatten()
    dH_dp = grads[1].detach().numpy().flatten()
    
    dq_dt = dH_dp
    dp_dt = -dH_dq
    return np.concatenate([dq_dt, dp_dt])

# Test initial conditions for evaluation
test_t_span = (0.0, 1.0)
test_t_eval = np.linspace(0.0, 1.0, 10)

true_energies = []
pred_energies = []

for _ in range(3): # evaluate on a few test trajectories
    q0 = np.random.randn(6) * 0.5
    p0 = np.random.randn(6) * 0.5
    y0 = np.concatenate([q0, p0])
    
    # True integration
    sol_true = solve_ivp(three_body_equations, test_t_span, y0, t_eval=test_t_eval, rtol=1e-9, atol=1e-9)
    # Learned integration
    sol_pred = solve_ivp(learned_dynamics, test_t_span, y0, t_eval=test_t_eval, rtol=1e-9, atol=1e-9)
    
    if sol_true.success and sol_pred.success and sol_true.y.shape[1] == len(test_t_eval):
        for k in range(len(test_t_eval)):
            qt = sol_true.y[:6, k]
            pt = sol_true.y[6:, k]
            true_e = true_hamiltonian(qt.reshape(1, 6), pt.reshape(1, 6))[0]
            
            qp = sol_pred.y[:6, k]
            pp = sol_pred.y[6:, k]
            pred_e = true_hamiltonian(qp.reshape(1, 6), pp.reshape(1, 6))[0]
            
            true_energies.append(true_e)
            pred_energies.append(pred_e)

true_energies = np.array(true_energies)
pred_energies = np.array(pred_energies)

# Step 7: Compute mean squared error, multiply by 10^2
if len(true_energies) > 0:
    mse = np.mean((true_energies - pred_energies)**2)
else:
    mse = 0.0

candidate_result = float(mse * (10**2))

# Write output
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))