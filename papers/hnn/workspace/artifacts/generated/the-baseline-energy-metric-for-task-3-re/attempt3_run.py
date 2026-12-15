import os
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

np.0 = 0
np.random.seed(0)
torch.manual_seed(0)

def pendulum_ode(t, y, b=0.1, g=9.81):
    q, p = y
    dqdt = p
    dpdt = -g * np.sin(q) - b * p
    return [dqdt, dpdt]

t_span = (0, 10)
t_eval = np.linspace(t_span[0], t_span[1], 2000)
y0 = [np.pi / 2.0, 0.0]
sol = solve_ivp(pendulum_ode, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)

q = sol.y[0]
p = sol.y[1]
dq_dt = p
dp_dt = -9.81 * np.sin(q) - 0.1 * p

data_q = q[:, None]
data_p = p[:, None]
data_dqdt = dq_dt[:, None]
data_dpdt = dp_dt[:, None]

split_idx = int(len(t_eval) * 4 / 5)

train_q = data_q[:split_idx]
train_p = data_p[:split_idx]
train_dqdt = data_dqdt[:split_idx]
train_dpdt = data_dpdt[:split_idx]

test_q = data_q[split_idx:]
test_p = data_p[split_idx:]
test_t = t_eval[split_idx:]

class HNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 1)
        self.tanh = nn.Tanh()

    def forward(self, q, p):
        x = torch.cat([q, p], dim=-1)
        out = self.tanh(self.fc1(x))
        out = self.tanh(self.fc2(out))
        H = self.fc3(out)
        return H

hnn_model = HNNModel()

optimizer = torch.optim.Adam(hnn_model.parameters(), lr=1e-3, weight_decay=1e-4)

q_tensor = torch.tensor(train_q, dtype=torch.float32, requires_grad=True)
p_tensor = torch.tensor(train_p, dtype=torch.float32, requires_grad=True)
target_dqdt = torch.tensor(train_dqdt, dtype=torch.float32)
target_dpdt = torch.tensor(train_dpdt, dtype=torch.float32)

hnn_model.train()
for step in range(2000):
    optimizer.zero_grad()
    
    H = hnn_model(q_tensor, p_tensor)
    
    grads = torch.autograd.grad(
        H, [q_tensor, p_tensor],
        grad_outputs=torch.ones_like(H),
        create_graph=True,
        retain_graph=True
    )
    dH_dq = grads[0]
    dH_dp = grads[1]
    
    pred_dqdt = dH_dp
    pred_dpdt = -dH_dq
    
    loss = torch.mean((pred_dqdt - target_dqdt) ** 2) + torch.mean((pred_dpdt - target_dpdt) ** 2)
    
    loss.backward()
    optimizer.step()

y0_test = [test_q[0, 0], test_p[0, 0]]
test_t_span = (test_t[0], test_t[-1])

def hnn_ode_func(t, y):
    hnn_model.eval()
    with torch.enable_grad():
        q_v = torch.tensor([y[0]], dtype=torch.float32, requires_grad=True)
        p_v = torch.tensor([y[1]], dtype=torch.float32, requires_grad=True)
        H = hnn_model(q_v, p_v)
        dH_dq, dH_dp = torch.autograd.grad(H, [q_v, p_v])
        dqdt = dH_dp.item()
        dpdt = -dH_dq.item() - 0.1 * p_v.item()
    return [dqdt, dpdt]

sol_pred = solve_ivp(hnn_ode_func, test_t_span, y0_test, t_eval=test_t, rtol=1e-9, atol=1e-9)

pred_q = sol_pred.y[0]
pred_p = sol_pred.y[1]

true_traj = np.hstack([test_q, test_p])
pred_traj = np.stack([pred_q, pred_p], axis=-1)

mse = np.mean((pred_traj - true_traj) ** 2)
candidate_result = float(mse * 10.0**3)

import json
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))