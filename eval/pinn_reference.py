"""A second implementation of the four PINN-I targets, used only to measure
how much the reported errors move from seed to seed.

Written from the text of arXiv 1711.10561, not ported from the authors' code,
and never shown to the generator. Where the paper is silent the choice is
listed in SETTINGS and repeated in docs/pinn_tolerance.md.

Needs torch. --device mps uses an Apple GPU, in float32 (the precision of
TensorFlow's default, which the paper's era used); cpu defaults to float64.
  python3 eval/pinn_reference.py --problem burgers --seed 0 --out burgers-0.json

The reference solutions and the Runge-Kutta tableau are numpy only, so they
are tested without torch.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

NU = 0.01 / np.pi

SETTINGS = {
    "optimizer": "scipy L-BFGS-B, maxcor=50, maxls=50, ftol=eps, gtol=1e-9",
    "init": "Glorot normal weights, zero biases",
    "inputs": "scaled to [-1, 1]",
    "sampling": "Latin hypercube collocation; data points drawn from the reference grid",
    "test_grid": "continuous: whole space-time grid; discrete: the final time",
    "schrodinger_norm": "relative L2 of |h|",
}


# --------------------------------------------------------- reference solutions

def burgers_exact(x: np.ndarray, t: float, nodes: int = 200) -> np.ndarray:
    """Cole-Hopf solution of u_t + u u_x = NU u_xx, u(0,x) = -sin(pi x)."""
    if t == 0:
        return -np.sin(np.pi * x)
    z, w = np.polynomial.hermite.hermgauss(nodes)
    y = x[:, None] - np.sqrt(4 * NU * t) * z[None, :]
    log_f = -np.cos(np.pi * y) / (2 * np.pi * NU) + np.log(w)[None, :]
    f = np.exp(log_f - log_f.max(axis=1, keepdims=True))
    return -(np.sin(np.pi * y) * f).sum(axis=1) / f.sum(axis=1)


def schrodinger_reference(n_x: int = 256, n_t: int = 201, substeps: int = 50):
    """Strang split-step Fourier solution of i h_t + 0.5 h_xx + |h|^2 h = 0."""
    x = -5 + 10 * np.arange(n_x) / n_x
    t = np.linspace(0, np.pi / 2, n_t)
    k = 2 * np.pi * np.fft.fftfreq(n_x, d=10 / n_x)
    dt = (t[1] - t[0]) / substeps
    linear = np.exp(-0.5j * k**2 * dt)
    h = (2 / np.cosh(x)).astype(complex)
    out = [h]
    for _ in range(n_t - 1):
        for _ in range(substeps):
            h = h * np.exp(0.5j * dt * np.abs(h) ** 2)
            h = np.fft.ifft(linear * np.fft.fft(h))
            h = h * np.exp(0.5j * dt * np.abs(h) ** 2)
        out.append(h)
    return x, t, np.array(out)


def allen_cahn_reference(times=(0.1, 0.9), n_x: int = 512, dt: float = 1e-4):
    """Fourier-spectral RK4 for u_t - 0.0001 u_xx + 5 u^3 - 5 u = 0."""
    x = -1 + 2 * np.arange(n_x) / n_x
    k = 2 * np.pi * np.fft.fftfreq(n_x, d=2 / n_x)

    def rhs(u):
        u_xx = np.real(np.fft.ifft(-(k**2) * np.fft.fft(u)))
        return 0.0001 * u_xx - 5 * u**3 + 5 * u

    u = x**2 * np.cos(np.pi * x)
    done, out = 0, []
    for target in times:
        for _ in range(round(target / dt) - done):
            a = rhs(u)
            b = rhs(u + 0.5 * dt * a)
            c = rhs(u + 0.5 * dt * b)
            d = rhs(u + dt * c)
            u = u + dt / 6 * (a + 2 * b + 2 * c + d)
        done = round(target / dt)
        out.append(u.copy())
    return x, out


def gauss_legendre_tableau(q: int):
    """Butcher A, b, c of the q-stage Gauss-Legendre implicit Runge-Kutta
    method. A comes from integrating the Legendre expansion of each Lagrange
    basis polynomial, which stays accurate at q = 500."""
    x, w = np.polynomial.legendre.leggauss(q)
    b, c = w / 2, (x + 1) / 2
    P = np.polynomial.legendre.legvander(x, q)  # P_0..P_q at the nodes
    integrals = np.empty((q, q))  # integral of P_k from -1 to x_i
    integrals[:, 0] = x + 1
    for k in range(1, q):
        integrals[:, k] = (P[:, k + 1] - P[:, k - 1]) / (2 * k + 1)
    A = (integrals * (2 * np.arange(q) + 1)) @ P[:, :q].T * (b / 2)[None, :]
    return A, b, c


def latin_hypercube(rng, n: int, lower, upper) -> np.ndarray:
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    u = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in lower])
    return lower + u * (upper - lower)


def relative_l2(predicted, exact) -> float:
    return float(np.linalg.norm(predicted - exact) / np.linalg.norm(exact))


# ------------------------------------------------------------------- training

def _tensor(torch, values):
    """A tensor in the run's precision, on the run's device."""
    return torch.as_tensor(np.asarray(values), dtype=torch.get_default_dtype(),
                           device=torch.get_default_device())


def _numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(float)


def _network(torch, rng, sizes):
    params = []
    for n_in, n_out in zip(sizes, sizes[1:]):
        weights = rng.normal(0.0, np.sqrt(2.0 / (n_in + n_out)), (n_in, n_out))
        params.append(_tensor(torch, weights).requires_grad_(True))
        params.append(torch.zeros(n_out, requires_grad=True))
    return params


def _forward(torch, params, x, scale, directions=(), second=None):
    """The network and its derivatives, carried forward through the layers.
    `directions` are input axes to differentiate once; `second` is the one
    axis also differentiated twice."""
    lower, upper = scale
    factor = 2.0 / (upper - lower)
    a = factor * (x - lower) - 1.0
    d = {i: torch.zeros_like(a) for i in directions}
    for i in directions:
        d[i][:, i] = factor[i]
    dd = None if second is None else torch.zeros_like(a)
    layers = list(zip(params[::2], params[1::2]))
    for n, (w, bias) in enumerate(layers):
        a = a @ w + bias
        d = {i: v @ w for i, v in d.items()}
        dd = None if dd is None else dd @ w
        if n == len(layers) - 1:
            break
        out = torch.tanh(a)
        slope = 1 - out**2
        if dd is not None:
            dd = slope * dd - 2 * out * slope * d[second] ** 2
        d = {i: slope * v for i, v in d.items()}
        a = out
    return a, d, dd


def _minimise(torch, params, loss_fn, max_iter: int):
    from scipy.optimize import minimize

    shapes = [p.shape for p in params]
    sizes = [p.numel() for p in params]

    def assign(flat):
        offset = 0
        with torch.no_grad():
            for p, shape, size in zip(params, shapes, sizes):
                p.copy_(_tensor(torch, flat[offset:offset + size].reshape(shape)))
                offset += size

    def value_and_grad(flat):
        assign(flat)
        for p in params:
            p.grad = None
        loss = loss_fn()
        loss.backward()
        grad = torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params
        ])
        return float(loss.detach()), _numpy(grad)

    start = np.concatenate([_numpy(p).ravel() for p in params])
    result = minimize(
        value_and_grad, start, jac=True, method="L-BFGS-B",
        options={"maxiter": max_iter, "maxfun": max_iter * 2, "maxcor": 50, "maxls": 50,
                 "ftol": float(np.finfo(float).eps), "gtol": 1e-9},
    )
    assign(result.x)
    return {"iterations": int(result.nit), "final_loss": float(result.fun), "stopped": str(result.message)}


def burgers(torch, seed: int, max_iter: int):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, 256)
    t = np.linspace(0, 1, 100)
    exact = np.array([burgers_exact(x, ti) for ti in t])

    pool = np.concatenate([
        np.column_stack([np.zeros_like(x), x]),
        np.column_stack([t, -np.ones_like(t)]),
        np.column_stack([t, np.ones_like(t)]),
    ])
    pool_u = np.concatenate([-np.sin(np.pi * x), np.zeros_like(t), np.zeros_like(t)])
    pick = rng.choice(len(pool), 100, replace=False)
    data = _tensor(torch, pool[pick])
    data_u = _tensor(torch, pool_u[pick, None])
    colloc = _tensor(torch, latin_hypercube(rng, 10000, [0, -1], [1, 1]))

    params = _network(torch, rng, [2] + [20] * 8 + [1])
    scale = (_tensor(torch, [0.0, -1.0]), _tensor(torch, [1.0, 1.0]))

    def loss():
        u_data = _forward(torch, params, data, scale)[0]
        u, d, u_xx = _forward(torch, params, colloc, scale, directions=(0, 1), second=1)
        f = d[0] + u * d[1] - NU * u_xx
        return ((u_data - data_u) ** 2).mean() + (f**2).mean()

    info = _minimise(torch, params, loss, max_iter)
    grid = np.array([[ti, xi] for ti in t for xi in x])
    with torch.no_grad():
        predicted = _numpy(_forward(torch, params, _tensor(torch, grid), scale)[0]).reshape(len(t), len(x))
    return relative_l2(predicted, exact), info


def schrodinger(torch, seed: int, max_iter: int):
    rng = np.random.default_rng(seed)
    x, t, h = schrodinger_reference()
    pick = rng.choice(len(x), 50, replace=False)
    initial = _tensor(torch, np.column_stack([np.zeros(50), x[pick]]))
    initial_h = _tensor(torch, np.column_stack([h[0, pick].real, h[0, pick].imag]))
    tb = latin_hypercube(rng, 50, [0], [np.pi / 2])[:, 0]
    left = _tensor(torch, np.column_stack([tb, -5 * np.ones(50)]))
    right = _tensor(torch, np.column_stack([tb, 5 * np.ones(50)]))
    colloc = _tensor(torch, latin_hypercube(rng, 20000, [0, -5], [np.pi / 2, 5]))

    params = _network(torch, rng, [2] + [100] * 4 + [2])
    scale = (_tensor(torch, [0.0, -5.0]), _tensor(torch, [np.pi / 2, 5.0]))

    def loss():
        h0 = _forward(torch, params, initial, scale)[0]
        hl, dl, _ = _forward(torch, params, left, scale, directions=(1,))
        hr, dr, _ = _forward(torch, params, right, scale, directions=(1,))
        out, d, out_xx = _forward(torch, params, colloc, scale, directions=(0, 1), second=1)
        u, v = out[:, 0], out[:, 1]
        square = u**2 + v**2
        f_real = -d[0][:, 1] + 0.5 * out_xx[:, 0] + square * u
        f_imag = d[0][:, 0] + 0.5 * out_xx[:, 1] + square * v
        return (
            ((h0 - initial_h) ** 2).sum(1).mean()
            + ((hl - hr) ** 2).sum(1).mean()
            + ((dl[1] - dr[1]) ** 2).sum(1).mean()
            + (f_real**2 + f_imag**2).mean()
        )

    info = _minimise(torch, params, loss, max_iter)
    grid = np.array([[ti, xi] for ti in t for xi in x])
    with torch.no_grad():
        out = _numpy(_forward(torch, params, _tensor(torch, grid), scale)[0])
    magnitude = np.sqrt(out[:, 0] ** 2 + out[:, 1] ** 2).reshape(len(t), len(x))
    return relative_l2(magnitude, np.abs(h)), info


def _discrete(torch, rng, x_data, u_data, x_test, u_test, sizes, q, dt, operator, boundary, max_iter):
    """One implicit Runge-Kutta step of size dt: the network gives the q stage
    values and the final value at x."""
    A, b, _ = gauss_legendre_tableau(q)
    weights = _tensor(torch, np.vstack([A, b]) * dt)  # (q+1, q)
    scale = (_tensor(torch, [-1.0]), _tensor(torch, [1.0]))
    xs = _tensor(torch, x_data[:, None])
    ends = _tensor(torch, [[-1.0], [1.0]])
    target = _tensor(torch, u_data[:, None])
    params = _network(torch, rng, sizes)

    def loss():
        u, d, u_xx = _forward(torch, params, xs, scale, directions=(0,), second=0)
        stages = operator(u[:, :q], d[0][:, :q], u_xx[:, :q])
        back = u + stages @ weights.T
        u_end, d_end, _ = _forward(torch, params, ends, scale, directions=(0,))
        return ((back - target) ** 2).sum() + boundary(u_end, d_end[0])

    info = _minimise(torch, params, loss, max_iter)
    with torch.no_grad():
        predicted = _numpy(_forward(torch, params, _tensor(torch, x_test[:, None]), scale)[0][:, -1])
    return relative_l2(predicted, u_test), info


def burgers_discrete(torch, seed: int, max_iter: int):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, 256)
    pick = rng.choice(len(x), 250, replace=False)
    return _discrete(
        torch, rng, x[pick], burgers_exact(x, 0.1)[pick], x, burgers_exact(x, 0.9),
        [1, 50, 50, 50, 501], 500, 0.8,
        operator=lambda u, u_x, u_xx: u * u_x - NU * u_xx,
        boundary=lambda u, u_x: (u**2).sum(),
        max_iter=max_iter,
    )


def allen_cahn(torch, seed: int, max_iter: int):
    rng = np.random.default_rng(seed)
    x, (start, end) = allen_cahn_reference()
    pick = rng.choice(len(x), 200, replace=False)
    return _discrete(
        torch, rng, x[pick], start[pick], x, end,
        [1, 200, 200, 200, 200, 101], 100, 0.8,
        operator=lambda u, u_x, u_xx: -0.0001 * u_xx + 5 * u**3 - 5 * u,
        boundary=lambda u, u_x: ((u[0] - u[1]) ** 2).sum() + ((u_x[0] - u_x[1]) ** 2).sum(),
        max_iter=max_iter,
    )


PROBLEMS = {
    "burgers": burgers,
    "schrodinger": schrodinger,
    "burgers-discrete": burgers_discrete,
    "allen-cahn": allen_cahn,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True, choices=sorted(PROBLEMS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-iter", type=int, default=50000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--precision", choices=["float32", "float64"],
                        help="default: float32 on mps (it has no float64), float64 on cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch

    precision = args.precision or ("float32" if args.device == "mps" else "float64")
    torch.set_default_dtype(getattr(torch, precision))
    torch.set_default_device(args.device)
    torch.set_num_threads(args.threads)
    started = time.time()
    error, info = PROBLEMS[args.problem](torch, args.seed, args.max_iter)
    result = {"problem": args.problem, "seed": args.seed, "relative_l2": error,
              "device": args.device, "precision": precision,
              "max_iter": args.max_iter, "seconds": round(time.time() - started, 1),
              "torch": torch.__version__, "settings": SETTINGS, **info}
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "settings"}))


if __name__ == "__main__":
    main()
