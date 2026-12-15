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

    def true_hamiltonian(q, p):
        return 2 * m * g * l * (1 - np.cos(q)) + (l**2 * p**2) / (2 * m)

    # To sample initial coordinates (q_0, p_0) with total energies uniformly distributed in [1.3, 2.3]:
    # H = 2mgl(1 - cos q) + l^2 p^2 / (2m)
    # We can sample q uniformly in some range where H is invertible or sample q and solve for p,
    # or sample q uniformly and p such that H lands in [1.3, 2.3].
    # Let's sample q uniformly in [-1.5, 1.5] and H uniformly in [1.3, 2.3], then compute p.
    # Note: 2mgl(1 - cos q) must be <= H. Max value of 2mgl(1 - cos q) for q in [-pi, pi] is 4mgl = 4*1*1*3 = 12.
    # For q in [-1.5, 1.5], max(1 - cos q) = 1 - cos(1.5) approx 1 - 0.07 = 0.93, so 2mgl(1-cos q) max is ~ 5.6.
    # Wait, H range is [1.3, 2.3]. Let's sample q uniformly in [-pi, pi] such that 2mgl(1 - cos q) <= 1.3.
    # Or simply sample q from uniform(-1.0, 1.0) and H from uniform(1.3, 2.3), ensuring H >= 2mgl(1 - cos q).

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

            t_span = (0, num_obs * dt)
            t_eval = np.linspace(0, (num_obs - 1) * dt, num_obs)
            sol = scipy.integrate.solve_ivp(pendulum_ode, t_span, [q0, p0], t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
            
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
    # Each observation is (q, p). We need time derivatives (dq/dt, dp/dt).
    # Using central/forward/backward differences on each trajectory.
    dt = 0.05
    train_inputs = []
    train_targets = []
    for traj in train_traj:
        # traj shape: (30, 2)
        q = traj[:, 0]
        p = traj[:, 1]
        # derivatives via gradient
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
        
        # Compute gradients dH / dq_p
        # H_val shape: (N, 1)
        grads = torch.autograd.grad(
            outputs=H_val,
            inputs=q_p,
            grad_outputs=torch.ones_like(H_val),
            create_graph=True,
            retain_graph=True
        )[0]
        
        dH_dq = grads[:, 0:1]
        dH_dp = grads[:, 1:2]
        
        # HNN equations of motion:
        # dq/dt = dH/dp
        # dp/dt = -dH/dq
        # Loss function (Equation 3):
        # L_HNN = || dH/dp - dq/dt ||^2 + || dH/dq + dp/dt ||^2
        dq_dt_true = train_targets[:, 0:1]
        dp_dt_true = train_targets[:, 1:2]
        
        loss = torch.mean((dH_dp - dq_dt_true)**2) + torch.mean((dH_dq + dp_dt_true)**2)
        
        loss.backward()
        optimizer.step()

    # Step 4: Evaluation Pipeline
    model.eval()

    # Define learned dynamics for solve_ivp
    def hnn_ode(t, y):
        # y is [q, p]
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

    # Ground truth dynamics function for test set comparison
    def true_ode(t, y):
        q, p = y
        dqdt = (l**2 * p) / m
        dpdt = -2 * m * g * l * np.sin(q)
        return [dqdt, dpdt]

    # Integrate each test trajectory starting from its initial point and compute MSE against ground truth
    mses = []
    t_eval = np.linspace(0, 29 * 0.05, 30)
    for traj in test_traj:
        y0 = traj[0] # start from noisy initial observation or clean? Usually test initial point. Let's use traj[0].
        # Solve with HNN
        sol_hnn = scipy.integrate.solve_ivp(hnn_ode, (0, 29 * 0.05), y0, t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
        # Solve true dynamics from same initial point for comparison
        sol_true = scipy.integrate.solve_ivp(true_ode, (0, 29 * 0.05), y0, t_eval=t_eval, method='RK4', rtol=1e-9, atol=1e-9)
        
        if sol_hnn.status != 0:
            # fallback if integration fails
            pred = np.zeros_like(sol_true.y)
        else:
            pred = sol_hnn.y # shape (2, 30)
            
        true = sol_true.y # shape (2, 30)
        
        mse = np.mean((pred - true)**2)
        mses.append(mse)

    mean_mse = float(np.mean(mses))
    candidate_result = mean_mse * 10**3

    json.dump({"candidate_result": float(candidate_result)}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()