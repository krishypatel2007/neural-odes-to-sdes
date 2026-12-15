import math
import torch
from nodes.solvers import euler, rk4

z0 = torch.tensor([1.0], dtype=torch.float64)
decay = lambda t, z: -z          # dz/dt = -z, exact z(1) = e^-1
exact = math.exp(-1.0)


def err(solver, n, f=decay, target=exact, start=z0):
    return abs(solver(f, start, 0.0, 1.0, n).item() - target)


def test_euler_converges():
    assert err(euler, 1000) < 1e-3


def test_rk4_converges():
    assert err(rk4, 10) < 1e-5


def test_euler_is_first_order():
    ratio = err(euler, 100) / err(euler, 200)   # halve h -> error halves
    assert 1.8 < ratio < 2.2


def test_rk4_is_fourth_order():
    ratio = err(rk4, 10) / err(rk4, 20)         # halve h -> error / 16
    assert 14 < ratio < 18


def test_rk4_handles_time_dependence():
    zero = torch.tensor([0.0], dtype=torch.float64)
    ramp = lambda t, z: torch.full_like(z, t)   # dz/dt = t, exact z(1) = 0.5
    assert err(rk4, 4, f=ramp, target=0.5, start=zero) < 1e-12


def test_preserves_shape():
    z = torch.randn(8, 3, dtype=torch.float64)
    assert euler(decay, z, 0.0, 1.0, 5).shape == z.shape
    assert rk4(decay, z, 0.0, 1.0, 5).shape == z.shape