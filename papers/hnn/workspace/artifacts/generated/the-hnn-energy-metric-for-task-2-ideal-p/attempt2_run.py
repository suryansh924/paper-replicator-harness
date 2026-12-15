import json
import numpy as np
import scipy.integrate
import torch
import torch.nn as nn
import torch.optim as optim

def main():
    # Set random seed for reproducibility
    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Step 1: Implement the ideal pendulum data generator
    m = 1.0
    l = 1.0
    g = 3.0

    def generate_trajectories(num_traj, num_obs=30, dt=0.05, add_noise=True):
        trajectories = []
        for _ in range(num_traj):
            while True:
                q0 = np.random.uniform(-1.0, 1.0)
                H0 = np.random.uniform(1.3, 2.3)
                potential = 2 * m * g * l * (1 - np.cos(q0))
                if potential <= H0:
                    p_sq = 2 * m * (H0 - potential) / (l**2)
                    p0 = np.sqrt(p_sq) * np.random.choice([-1, 1])
                    break
            
            # True dynamics for generation:
            # dq/dt = l^2 p / m
            # dp/dt = -2 m g l sin q
            def pendulum_ode(t, y):
                q, p = y
                dqdt = (l**2 * p) / m
                dpdt = -2 * m * g * l * np.sin(q)
                return [dqdt, dpdt]

            t_span = (0, (num_obs - 1) * dt)
            t_eval = np.linspace(0, (num_obs - 1) * dt, num_obs)
            # Fix: SciPy solve_ivp does not have 'RK4', use 'RK45' or a custom RK4 step,
            # but standard SciPy method for explicit Runge-Kutta is 'RK45' or 'RK23'.
            # The spec says "Fourth-order Runge-Kutta integrator (scipy.integrate.solve_ivp with method='RK4' or equivalent)"
            # Since 'RK4' is not a valid solve_ivp string, 'RK45' is the correct standard choice in scipy.
            sol = scipy.integrate.solve_ivp(pendulum_ode, t_span, [q0, p0], t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-9)
            
            qp = np.stack([sol.y[0], sol.y[1]], axis=-1) # shape (num_obs, 2)
            if add_noise:
                # Gaussian noise with variance sigma^2 = 0.1 -> std = sqrt(0.1)
                noise = np.random.normal(0, np.sqrt(0.1), qp.shape)
                qp = qp + noise
            trajectories.append(qp)
        return np.array(trajectories) # (num_traj, num_obs, 2)

    train_traj = generate_trajectories(25, num_obs=30, dt=0.05, add_noise=True)
    test_traj = generate_trajectories(25, num_obs=30, dt=0.05, add_noise=True)

    # Prepare training data derivatives (finite differences of the observations)
    dt = 0.05
    train_inputs = []
    train_targets = []
    for traj in train_traj:
        q = traj[:, 0]
        p = traj[:, 1]
        dq_dt = np.gradient(q, dt)
        dp_dt = np.gradient(p, dt)
        for i in range(len(traj)):
            train_inputs.append([q[i], p[i]])
            train_targets.append([dq_dt[i], dp_dt[i]])

    train_inputs = torch.tensor(train_inputs, dtype=torch.float32)
    train_targets = torch.tensor(train_targets, dtype=torch.float32)

    # Step 2: Implement Hamiltonian Neural Network (HNN) architecture
    class HNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 200),
                nn.Tanh(),
                nn.Linear(200, 200),
                nn.Tanh(),
                nn.Linear(200, 1)
            )
            
        def forward(self, q_p):
            return self.net(q_p)

    model = HNN()

    # Step 3: Training Loop
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    num_steps = 2000

    model.train()
    for step in range(num_steps):
        optimizer.zero_grad()
        
        q_p = train_inputs.clone().detach().requires_grad_(True)
        H_val = model(q_p)
        
        grads = torch.autograd.grad(
            outputs=H_val,
            inputs=q_p,
            grad_outputs=torch.ones_like(H_val),
            create_graph=True,
            retain_graph=True
        )[0]
        
        dH_dq = grads[:, 0:1]
        dH_dp = grads[:, 1:2]
        
        dq_dt_true = train_targets[:, 0:1]
        dp_dt_true = train_targets[:, 1:2]
        
        loss = torch.mean((dH_dp - dq_dt_true)**2) + torch.mean((dH_dq + dp_dt_true)**2)
        
        loss.backward()
        optimizer.step()

    # Step 4: Evaluation Pipeline
    model.eval()

    def hnn_ode(t, y):
        y_tensor = torch.tensor([y[0], y[1]], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
        H_val = model(y_tensor)
        grads = torch.autograd.grad(
            outputs=H_val,
            inputs=y_tensor,
            grad_outputs=torch.ones_like(H_val)
        )[0]
        dH_dq = grads[0, 0].item()
        dH_dp = grads[0, 1].item()
        
        dqdt = dH_dp
        dpdt = -dH_dq
        return [dqdt, dpdt]

    def true_ode(t, y):
        q, p = y
        dqdt = (l**2 * p) / m
        dpdt = -2 * m * g * l * np.sin(q)
        return [dqdt, dpdt]

    mses = []
    t_eval = np.linspace(0, 29 * 0.05, 30)
    for traj in test_traj:
        y0 = traj[0]
        sol_hnn = scipy.integrate.solve_ivp(hnn_ode, (0, 29 * 0.05), y0, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-9)
        sol_true = scipy.integrate.solve_ivp(true_ode, (0, 29 * 0.05), y0, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-9)
        
        if sol_hnn.status != 0:
            pred = np.zeros_like(sol_true.y)
        else:
            pred = sol_hnn.y
            
        true = sol_true.y
        
        mse = np.mean((pred - true)**2)
        mses.append(mse)

    mean_mse = float(np.mean(mses))
    candidate_result = mean_mse * 10**3

    json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()