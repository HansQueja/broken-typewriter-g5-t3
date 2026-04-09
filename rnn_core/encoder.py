"""
rnn_core/encoder.py

Reads an input sequence one token at a time,
updates a hidden state at each step, and returns the final
hidden state as the context vector for the decoder.

    h_t = tanh( Wxh @ x_t  +  Whh @ h_{t-1}  +  bh )

The final h_T is the only thing passed to the decoder.
"""

import numpy as np
from typing import Dict, List

from .utils import tanh_deriv, clip_grad


class EncoderRNN:
    """
    Single-layer RNN used as the encoder in a seq2seq model.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        scale = 0.1
        # Weight matrices
        self.Wxh = np.random.randn(hidden_size, input_size)  * scale  # input  -> hidden
        self.Whh = np.random.randn(hidden_size, hidden_size) * scale  # hidden -> hidden
        self.bh  = np.zeros((hidden_size, 1))                          # hidden bias

        self.hidden_size = hidden_size
        self._reset_cache()

    # ============================================================
    # Cache management
    # ============================================================

    def _reset_cache(self) -> None:
        """Clear stored inputs and hidden states from the last forward pass."""
        self.cache_inputs  : List[np.ndarray] = []  # x_t at each step
        self.cache_hiddens : List[np.ndarray] = []  # h_t (index 0 = h_0 = zeros)

    # ============================================================
    # Forward pass
    # ============================================================

    def forward(self, x_seq: List[np.ndarray]) -> np.ndarray:
        """
        Run the encoder over the full input sequence.

        Stores x_t and h_t at every step so backward() can reuse them
        without recomputing.
        """
        self._reset_cache()

        h = np.zeros((self.hidden_size, 1))
        self.cache_hiddens.append(h)                  # h_0 — zero initial state

        for x in x_seq:
            self.cache_inputs.append(x)
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            self.cache_hiddens.append(h)              # h_1 … h_T

        return self.cache_hiddens[-1]                 # context vector = h_T

    # ============================================================
    # Backward pass (BPTT)
    # ============================================================

    def backward(self, dh_context: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Backpropagation through time for the encoder
        """
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh  = np.zeros_like(self.bh)
        dh   = dh_context

        for t in reversed(range(len(self.cache_inputs))):
            # Gradient through tanh activation at step t
            dh_raw = dh * tanh_deriv(self.cache_hiddens[t + 1])

            # Accumulate weight gradients
            dWxh += dh_raw @ self.cache_inputs[t].T
            dWhh += dh_raw @ self.cache_hiddens[t].T
            dbh  += dh_raw

            # Propagate gradient to the previous hidden state
            dh = self.Whh.T @ dh_raw

        return {'Wxh': dWxh, 'Whh': dWhh, 'bh': dbh}

    # ============================================================
    # SGD update
    # ============================================================

    def update(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        self.Wxh -= lr * clip_grad(grads['Wxh'])
        self.Whh -= lr * clip_grad(grads['Whh'])
        self.bh  -= lr * clip_grad(grads['bh'])

    # ============================================================
    # Helper method
    # ============================================================

    def __repr__(self) -> str:
        n_params = (self.Wxh.size + self.Whh.size + self.bh.size)
        return (f"EncoderRNN("
                f"input_size={self.Wxh.shape[1]}, "
                f"hidden_size={self.hidden_size}, "
                f"params={n_params:,})")