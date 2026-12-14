import torch
from nodes.utils import set_seed

def test_set_seed_is_reproducible():
    set_seed(0)
    a = torch.randn(5)
    set_seed(0)
    b = torch.randn(5)

    assert torch.equal(a, b)

def test_torchdiffeq_imports():
    from torchdiffeq import odeint, odeint_adjoint

