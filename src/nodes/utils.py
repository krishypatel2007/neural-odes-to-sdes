import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make runs reproducible: same seed, same random numbers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)