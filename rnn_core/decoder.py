"""
rnn_core/decoder.py

Starts from the encoder's context vector and generates
output tokens one at a time.

    s_t = tanh( Wxh @ x_t  +  Whh @ s_{t-1}  +  bh )
    y_t = softmax( Why @ s_t  +  by )

Two operating modes
Training  — teacher forcing: the true previous token is fed as x_t,
            regardless of what the model actually predicted.
Inference — free-running: the model's own argmax prediction at step t
            is fed as x_{t+1}, until EOS is emitted or max_len is reached.

"""

import numpy as np
from typing import Dict, List, Tuple

from .utils import softmax, tanh_deriv, clip_grad


class DecoderRNN:
    """
    Single-layer Elman RNN used as the decoder in a seq2seq model.

    Parameters
    input_size  : vocabulary size of the decoder input (= one-hot length)
    hidden_size : number of hidden units — must match the encoder's hidden_size
    output_size : vocabulary size of the decoder output (often = input_size)
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        scale = 0.1
        # Weight matrices
        self.Wxh = np.random.randn(hidden_size, input_size)  * scale  # input  -> hidden
        self.Whh = np.random.randn(hidden_size, hidden_size) * scale  # hidden -> hidden
        self.Why = np.random.randn(output_size, hidden_size) * scale  # hidden -> output logits
        self.bh  = np.zeros((hidden_size, 1))
        self.by  = np.zeros((output_size, 1))

        self.hidden_size = hidden_size
        self.output_size = output_size
        self._reset_cache()

    # ============================================================
    # Cache management
    # ============================================================

    def _reset_cache(self) -> None:
        """Clear stored tensors from the last forward pass."""
        self.cache_inputs  : List[np.ndarray] = []  # decoder input x_t at each step
        self.cache_hiddens : List[np.ndarray] = []  # s_t (index 0 = context = s_0)
        self.cache_outputs : List[np.ndarray] = []  # softmax distributions y_t

    # ============================================================
    # Forward pass
    # ============================================================

    def forward(
        self,
        context: np.ndarray,
        dec_input_seq: List[np.ndarray]
    ) -> List[np.ndarray]:
        """
        Forward pass through the decoder.

        The first element of dec_input_seq should always be a <SOS> one-hot
        vector. Subsequent elements are the true target tokens shifted by one.
        """
        self._reset_cache()

        h = context
        self.cache_hiddens.append(h)          # s_0 = context vector

        for x in dec_input_seq:
            self.cache_inputs.append(x)
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            y = softmax(self.Why @ h + self.by)
            self.cache_hiddens.append(h)
            self.cache_outputs.append(y)

        return self.cache_outputs

    # ============================================================
    # Backward pass (BPTT)
    # ============================================================

    def backward(
        self,
        target_indices: List[int]
    ) -> Tuple[float, Dict[str, np.ndarray], np.ndarray]:
        """
        Backpropagation through time for the decoder.
        """
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh  = np.zeros_like(self.bh)
        dby  = np.zeros_like(self.by)

        dh_next    = np.zeros((self.hidden_size, 1))
        total_loss = 0.0
        T          = len(target_indices)

        for t in reversed(range(T)):
            y_pred = self.cache_outputs[t]           # (output_size, 1)
            target = target_indices[t]

            # Cross-entropy loss at this step
            total_loss += -np.log(y_pred[target, 0] + 1e-8)

            # Combined softmax + cross-entropy gradient:
            #   d(loss)/d(pre-softmax logits) = y_pred - one_hot(target)
            dy         = y_pred.copy()
            dy[target] -= 1.0

            h_t = self.cache_hiddens[t + 1]          # current step's hidden state

            # Output layer gradients
            dWhy += dy @ h_t.T
            dby  += dy

            # Hidden state gradient = contribution from output + from future step
            dh     = self.Why.T @ dy + dh_next
            dh_raw = dh * tanh_deriv(h_t)

            # Recurrent weight gradients
            dWxh += dh_raw @ self.cache_inputs[t].T
            dWhh += dh_raw @ self.cache_hiddens[t].T
            dbh  += dh_raw

            # Pass gradient to the previous step
            dh_next = self.Whh.T @ dh_raw

        # After the loop, dh_next is the gradient w.r.t. s_0 = context
        grads = {'Wxh': dWxh, 'Whh': dWhh, 'Why': dWhy, 'bh': dbh, 'by': dby}
        return total_loss, grads, dh_next

    # ============================================================
    # SGD update
    # ============================================================

    def update(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        """
        Apply one SGD step with gradient clipping.
        """
        self.Wxh -= lr * clip_grad(grads['Wxh'])
        self.Whh -= lr * clip_grad(grads['Whh'])
        self.Why -= lr * clip_grad(grads['Why'])
        self.bh  -= lr * clip_grad(grads['bh'])
        self.by  -= lr * clip_grad(grads['by'])

    # ============================================================
    # Free-running inference
    # ============================================================

    def predict(
        self,
        context: np.ndarray,
        sos_vec: np.ndarray,
        eos_idx: int,
        max_len: int = 20
    ) -> List[int]:
        """
        Generate output tokens.
        """
        h = context
        x = sos_vec.copy()
        predicted_indices = []

        for _ in range(max_len):
            h   = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            y   = softmax(self.Why @ h + self.by)
            idx = int(np.argmax(y))

            if idx == eos_idx:
                break

            predicted_indices.append(idx)
            # Feed prediction back as next input
            x        = np.zeros_like(sos_vec)
            x[idx]   = 1.0

        return predicted_indices

    # ============================================================
    # Helper methods
    # ============================================================

    def __repr__(self) -> str:
        n_params = (self.Wxh.size + self.Whh.size +
                    self.Why.size + self.bh.size + self.by.size)
        return (f"DecoderRNN("
                f"input_size={self.Wxh.shape[1]}, "
                f"hidden_size={self.hidden_size}, "
                f"output_size={self.output_size}, "
                f"params={n_params:,})")