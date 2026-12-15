import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
import json

def generate_data(seed, n_traj=25, n_obs=30, t_end=5.0, sigma=0.1):
    rng = np.random.RandomState(seed)
    
    all_q = []
    all_p = []
    
    for _ in range(n_traj):
        E0 = rng.uniform(0.2, 1.0)
        theta = rng.uniform(0, 2 * np.pi)
        q0 = np.sqrt(2 * E0) * np.cos(theta)
        p0 = np.sqrt(2 * E0) * np.sin(theta)
        
        def ode(t, y):
            q, p = y
            return [p, -q]
        
        t_eval = np.linspace(0, t_end, n_obs)
        sol = solve_ivp(ode, [0, t_end], [q0, p0], method='RK45',
                        t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        all_q.append(sol.y[0])
        all_p.append(sol.y[1])
    
    q = np.concatenate(all_q)
    p = np.concatenate(all_p)
    
    # Add Gaussian noise
    q_noisy = q + rng.normal(0, sigma, size=q.shape)
    p_noisy = p + rng.normal(0, sigma, size=p.shape)
    
    # Analytic derivative targets at noisy coordinates
    dq_target = p_noisy.copy()
    dp_target = -q_noisy.copy()
    
    return q_noisy, p_noisy, dq_target, dp_target

class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 200),
            nn.Tanh(),
            nn.Linear(200, 200),
            nn.Tanh(),
            nn.Linear(200, 2)
        )
    
    def forward(self, x):
        return self.net(x)

def train_and_evaluate(seed):
    # Step 1: Generate data
    q_noisy, p_noisy, dq_target, dp_target = generate_data(seed)
    
    N = len(q_noisy)  # 750
    
    # Prepare tensors
    X = torch.tensor(np.stack([q_noisy, p_noisy], axis=1), dtype=torch.float32)
    Y = torch.tensor(np.stack([dq_target, dp_target], axis=1), dtype=torch.float32)
    
    # Step 2: Build network
    torch.manual_seed(seed)
    model = BaselineNet()
    
    # Step 3: Training loop
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    model.train()
    for step in range(2000):
        optimizer.zero_grad()
        pred = model(X)
        # Loss: mean over points of squared L2 norm (sum over output dims)
        # L = (1/N) * sum_i [(dq_hat - dq)^2 + (dp_hat - dp)^2]
        diff = pred - Y
        loss = (diff ** 2).sum() / N
        loss.backward()
        optimizer.step()
    
    # Step 4: Compute final train loss
    model.eval()
    with torch.no_grad():
        pred = model(X)
        diff = pred - Y
        final_loss = ((diff ** 2).sum() / N).item()
    
    return final_loss

# Run over multiple seeds and average
n_seeds = 10
losses = []
for i in range(n_seeds):
    seed = i * 42 + 7
    loss = train_and_evaluate(seed)
    losses.append(loss)
    print(f"Seed {seed}: loss = {loss:.6f}, loss*1e3 = {loss*1e3:.4f}")

mean_loss = np.mean(losses)
candidate_result = float(mean_loss * 1e3)
print(f"\nMean loss * 1e3 = {candidate_result:.4f}")

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))