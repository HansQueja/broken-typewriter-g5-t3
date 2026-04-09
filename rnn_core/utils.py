"""
rnn_core/utils.py

These are low-level math helpers used across the encoder, decoder, and training loop.
"""

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (e.sum() + 1e-8)


def tanh_deriv(h: np.ndarray) -> np.ndarray:
    """
    Derivative of tanh given its OUTPUT value h = tanh(z).

    Formula: d(tanh)/dz = 1 - tanh(z)^2 = 1 - h^2
    """
    return 1.0 - h ** 2


def clip_grad(g: np.ndarray, limit: float = 5.0) -> np.ndarray:
    """
    Clip gradient values to [-limit, +limit] element-wise.

    Prevents exploding gradients, which are common in raw RNNs
    trained on longer sequences.
    """
    return np.clip(g, -limit, limit)