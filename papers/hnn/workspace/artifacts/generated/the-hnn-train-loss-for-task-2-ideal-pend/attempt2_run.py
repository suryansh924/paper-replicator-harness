import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

def main():
    # Set random seed for reproducibility
    np.random.seed(0)
    torch.manual_seed(0)

    # Parameters
    m = 1.0
    l = 1.0
    g = 3.0

    # Step 1: Dataset Generation
    # True Hamiltonian: H = 2mgl(1 - cos q) + (l^2 p^2) / (2m)
    # Equations of motion from Hamilton's equations:
    # dq/dt =  dH/dp = l^2 p / m
    # dp/dt = -dH/dq = -2mgl sin q

    def true_dynamics(y):
        # y = [q, p]
        q, p = y[0], y[1]
        dq_dt = (l**2 * p) / m
        dp_dt = -2 * m * g * l * np.sin(q)
        return np.array([dq_dt, dp_dt])

    def generate_trajectories(num_trajectories=25, num_obs=30, dt=0.05):
        trajectories = []
        # We need initial conditions with total energies in [1.3, 2.3]
        # H = 2mgl(1 - cos q) + l^2 p^2 / (2m)
        for _ in range(num_trajectories):
            while True:
                q0 = np.random.uniform(-1.0, 1.0)
                E0 = np.random.uniform(1.3, 2.3)
                potential = 2 * m * g * l * (1 - np.cos(q0))
                if potential <= E0:
                    kinetic = E0 - potential
                    p_sq = 2 * m * kinetic / (l**2)
                    p0 = np.sqrt(p_sq) * np.random.choice([-1, 1])
                    break
                
            # Integrate via Runge-Kutta 4
            traj = np.zeros((num_obs, 2))
            y = np.array([q0, p0])
            for i in range(num_obs):
                traj[i] = y
                # RK4 step
                k1 = true_dynamics(y)
                k2 = true_dynamics(y + 0.5 * dt * k1)
                k3 = true_dynamics(y + 0.5 * dt * k2)
                k4 = true_dynamics(y + dt * k3)
                y = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
                
            # Add Gaussian noise with variance sigma^2 = 0.1 (std dev = sqrt(0.1))
            noise = np.random.normal(0, np.sqrt(0.1), size=traj.shape)
            traj_noisy = traj + noise
            trajectories.append(traj_noisy)
            
        return trajectories

    train_trajs = generate_trajectories(num_trajectories=25, num_obs=30, dt=0.05)

    dt = 0.05
    inputs = []
    targets = [] # [dq/dt, dp/dt]

    for traj in train_trajs:
        dqdt_dpdt = np.gradient(traj, dt, axis=0)
        for i in range(len(traj)):
            inputs.append(traj[i])
            targets.append(dqdt_dpdt[i])

    inputs = np.array(inputs, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)

    X = torch.tensor(inputs, requires_grad=True)
    Y_dot = torch.tensor(targets)

    # Step 2: HNN Model Construction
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
            
        def forward(self, x):
            return self.net(x)

    model = HNN()

    # Step 3: Loss Function and Training Loop
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    num_steps = 2000
    for step in range(num_steps):
        optimizer.zero_grad()
        
        # Ensure X requires grad for each training step
        if not X.requires_grad:
            X.requires_grad_(True)
        
        H = model(X) # shape (N, 1)
        
        grads = torch.autograd.grad(
            H.sum(), X, create_graph=True
        )[0] # shape (N, 2)
        
        dH_dq = grads[:, 0:1]
        dH_dp = grads[:, 1:2]
        
        dq_dt_true = Y_dot[:, 0:1]
        dp_dt_true = Y_dot[:, 1:2]
        
        loss_p = torch.sum((dH_dp - dq_dt_true) ** 2)
        loss_q = torch.sum((dH_dq + dp_dt_true) ** 2)
        loss = loss_p + loss_q
        
        loss.backward()
        optimizer.step()

    # Step 4: Evaluation and Output
    model.eval()
    X_eval = X.detach().clone().requires_grad_(True)
    H_final = model(X_eval)
    grads_final = torch.autograd.grad(H_final.sum(), X_eval, create_graph=False)[0]
    dH_dq_final = grads_final[:, 0:1]
    dH_dp_final = grads_final[:, 1:2]
    
    mse_p = torch.mean((dH_dp_final - Y_dot[:, 0:1]) ** 2)
    mse_q = torch.mean((dH_dq_final + Y_dot[:, 1:2]) ** 2)
    train_loss = (mse_p + mse_q).item()

    candidate_result = float(train_loss * (10**3))

    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()