import os
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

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

class BaselineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 2)
        self.tanh = nn.Tanh()

    def forward(self, x):
        out = self.tanh(self.fc1(x))
        out = self.tanh(self.fc2(out))
        out = self.fc3(out)
        return out

baseline_model = BaselineModel()

optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-3, weight_decay=1e-4)

X_train = torch.tensor(np.hstack([train_q, train_p]), dtype=torch.float32)
Y_train = torch.tensor(np.hstack([train_dqdt, train_dpdt]), dtype=torch.float32)

baseline_model.train()
for step in range(2000):
    optimizer.zero_grad()
    pred = baseline_model(X_train)
    loss = torch.mean((pred - Y_train) ** 2)
    loss.backward()
    optimizer.step()

y0_test = [test_q[0, 0], test_p[0, 0]]
test_t_span = (test_t[0], test_t[-1])

def baseline_ode_func(t, y):
    baseline_model.eval()
    with torch.no_grad():
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        dydt = baseline_model(y_tensor).squeeze(0).numpy()
    return dydt

sol_pred = solve_ivp(baseline_ode_func, test_t_span, y0_test, t_eval=test_t, rtol=1e-9, atol=1e-9)

pred_q = sol_pred.y[0]
pred_p = sol_pred.y[1]

true_traj = np.hstack([test_q, test_p])
pred_traj = np.stack([pred_q, pred_p], axis=-1)

mse = np.mean((pred_traj - true_traj) ** 2)
candidate_result = float(mse * 10.0**3)

import json
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))