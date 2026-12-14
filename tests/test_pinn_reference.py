"""The numpy half of the reference implementation: solutions and tableau."""

import numpy as np

from eval import pinn_reference as ref


def test_tableau_satisfies_the_order_conditions_even_at_500_stages():
    for q in (2, 100, 500):
        A, b, c = ref.gauss_legendre_tableau(q)
        assert np.allclose(b.sum(), 1)
        assert np.allclose(A.sum(axis=1), c, atol=1e-10)
        assert np.allclose(A @ c, c**2 / 2, atol=1e-10)
        assert np.allclose(b @ c**3, 0.25)


def test_two_stage_tableau_is_the_textbook_one():
    A, _, _ = ref.gauss_legendre_tableau(2)
    r = np.sqrt(3) / 6
    assert np.allclose(A, [[0.25, 0.25 - r], [0.25 + r, 0.25]])


def test_burgers_solution_satisfies_the_equation_and_boundaries():
    x, h, t = np.array([-0.6, -0.2, 0.3, 0.8]), 1e-4, 0.3
    u = ref.burgers_exact(x, t)
    u_t = (ref.burgers_exact(x, t + h) - ref.burgers_exact(x, t - h)) / (2 * h)
    up, um = ref.burgers_exact(x + h, t), ref.burgers_exact(x - h, t)
    residual = u_t + u * (up - um) / (2 * h) - ref.NU * (up - 2 * u + um) / h**2
    assert np.abs(residual).max() < 1e-4
    assert np.abs(ref.burgers_exact(np.array([-1.0, 1.0]), 0.7)).max() < 1e-10


def test_schrodinger_conserves_mass_and_allen_cahn_stays_bounded():
    _, _, h = ref.schrodinger_reference(n_t=11, substeps=200)
    mass = (np.abs(h) ** 2).sum(axis=1)
    assert np.allclose(mass, mass[0])
    _, (start, end) = ref.allen_cahn_reference(dt=5e-4)
    assert np.abs(start).max() <= 1.01 and np.abs(end).max() <= 1.01


def test_relative_error_and_latin_hypercube():
    assert ref.relative_l2(np.array([2.0]), np.array([1.0])) == 1.0
    points = ref.latin_hypercube(np.random.default_rng(0), 10, [0, -1], [1, 1])
    assert sorted((points[:, 0] * 10).astype(int)) == list(range(10))
