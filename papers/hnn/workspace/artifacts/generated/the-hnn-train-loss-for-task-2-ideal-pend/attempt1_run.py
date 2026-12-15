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
        # Let's sample q uniformly in [-1, 1] and solve for p given energy E in [1.3, 2.3]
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

    # Prepare training data: observations and time derivatives (estimated via finite differences)
    # For 30 observations, we can compute finite differences for the first 29, or central differences.
    # Let's use forward/backward/central differences or simple dt derivatives.
    # Standard HNN dataset preparation: compute dq/dt, dp/dt from consecutive points or using known dt=0.05.
    dt = 0.05
    inputs = []
    targets = [] # [dq/dt, dp/dt]

    for traj in train_trajs:
        # traj shape: (30, 2)
        # We can use central difference for interior, forward/backward for endpoints, or simple differences.
        # Let's use numpy gradient along axis 0 with spacing dt
        dqdt_dpdt = np.gradient(traj, dt, axis=0)
        for i in range(len(traj)):
            inputs.append(traj[i])
            targets.append(dqdt_dpdt[i])

    inputs = np.array(inputs, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)

    X = torch.tensor(inputs, requires_grad=True)
    Y_dot = torch.tensor(targets)

    # Step 2: HNN Model Construction
    # 3 layers, 200 hidden units, tanh activations, scalar output H_theta(q, p)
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
    # Optimizer: Adam with lr = 10^-3, weight decay = 10^-4
    # Batch size: Total number of examples in the training set
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    num_steps = 2000
    for step in range(num_steps):
        optimizer.zero_grad()
        
        # Forward pass to get H
        # X shape: (N, 2), where X[:, 0] is q, X[:, 1] is p
        H = model(X) # shape (N, 1)
        
        # Compute gradients dH/dx = [dH/dq, dH/dp]
        # torch.autograd.grad needs create_graph=True if we needed second derivatives, but loss is L2 distance to targets
        grads = torch.autograd.grad(
            H.sum(), X, create_graph=True
        )[0] # shape (N, 2)
        
        dH_dq = grads[:, 0:1]
        dH_dp = grads[:, 1:2]
        
        # Hamilton's equations:
        # dq/dt =  dH/dp => dH/dp - dq/dt = 0
        # dp/dt = -dH/dq => dH/dq + dp/dt = 0
        
        dq_dt_true = Y_dot[:, 0:1]
        dp_dt_true = Y_dot[:, 1:2]
        
        # Loss function (Equation 3):
        # L_HNN = || dH/dp - dq/dt ||_2^2 + || dH/dq + dp/dt ||_2^2
        loss_p = torch.sum((dH_dp - dq_dt_true) ** 2)
        loss_q = torch.sum((dH_dq + dp_dt_true) ** 2)
        loss = loss_p + loss_q
        
        loss.backward()
        optimizer.step()

    # Step 4: Evaluation and Output
    # Compute final train loss over the training dataset (mean or sum? The spec says "train loss", 
    # usually MSE sum or mean. Let's compute it exactly as defined in Eq 3 summed or averaged 
    # over batch. Since batch size = total examples, loss.item() is the total sum or we check standard usage. 
    # Wait, let's verify if loss is sum or mean. PyTorch sum() was used above. 
    # Let's compute the exact scalar value as computed by the loss formulation above divided by batch size or as is.
    # In standard HNN repo (Greydanus et al.), loss is mean squared error or sum? 
    # Eq 3: L_HNN = || dH/dp - dq/dt ||_2^2 + || dH/dq + dp/dt ||_2^2 (vector 2-norm squared, which is sum of squared residuals).
    # Let's compute the exact value of loss.item() divided by number of samples or total sum? 
    # Usually loss is averaged over batch size in PyTorch by default if using MSELoss(reduction='mean'), 
    # but here we used torch.sum(), which is total squared error over all examples. 
    # Let's check typical reporting: loss per sample or total loss? Table 1 in HNN paper reports train loss. 
    # Let's check if it's mean squared error per point: loss / len(X).
    # Let's compute mean squared error per component or sum? Equation 3 uses squared L2 norm over the batch / dataset. 
    # Let's compute the mean over samples to be consistent with standard loss reporting: loss.item() / len(X).
    
    with torch.no_grad():
        H_final = model(X)
    grads_final = torch.autograd.grad(H_final.sum(), X, create_graph=False)[0]
    dH_dq_final = grads_final[:, 0:1]
    dH_dp_final = grads_final[:, 1:2]
    
    mse_p = torch.mean((dH_dp_final - Y_dot[:, 0:1]) ** 2)
    mse_q = torch.mean((dH_dq_final + Y_dot[:, 1:2]) ** 2)
    train_loss = (mse_p + mse_q).item() # Mean loss per example

    candidate_result = float(train_loss * (10**3))

    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()