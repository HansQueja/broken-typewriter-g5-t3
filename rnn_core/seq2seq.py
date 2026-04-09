"""
rnn_core/seq2seq.py

The glue layer that chains EncoderRNN and DecoderRNN into a single trainable model.

What it does:
- Run encoder forward → pass context to decoder forward
- Chain decoder BPTT → encoder BPTT
- Apply SGD updates to both components
- Expose a clean train() loop and a predict() convenience method
"""

import random
from typing import List, Tuple

import numpy as np

from .encoder import EncoderRNN
from .decoder import DecoderRNN


# Type alias for a single training example
Example = Tuple[
    List[np.ndarray],   # enc_input  — list of one-hot vectors
    List[np.ndarray],   # dec_input  — list of one-hot vectors (teacher-forced, starts with SOS)
    List[int],          # dec_target — list of target token indices
]


class Seq2Seq:
    """
    Combines an EncoderRNN and a DecoderRNN into a single seq2seq model.
    """

    def __init__(self, encoder: EncoderRNN, decoder: DecoderRNN, lr: float = 0.01) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.lr      = lr

    # ============================================================
    # Single training step
    # ============================================================

    def train_step(
        self,
        enc_input  : List[np.ndarray],
        dec_input  : List[np.ndarray],
        dec_target : List[int],
    ) -> float:
        """
        One complete forward → loss → backward → SGD cycle on a single example.
        """
        # Forward pass
        context = self.encoder.forward(enc_input)
        self.decoder.forward(context, dec_input)

        # Backward pass where decoder first, then encoder
        loss, dec_grads, dh_context = self.decoder.backward(dec_target)
        enc_grads = self.encoder.backward(dh_context)

        # Parameter updates
        self.decoder.update(dec_grads, self.lr)
        self.encoder.update(enc_grads, self.lr)

        return loss

    # ============================================================
    # Full training loop
    # ============================================================

    def train(
        self,
        dataset    : List[Example],
        epochs     : int = 1000,
        print_every: int = 100,
    ) -> List[float]:
        """
        Train the model over multiple epochs.
        """
        losses = []

        for epoch in range(epochs):
            random.shuffle(dataset)

            epoch_loss = sum(
                self.train_step(enc_inp, dec_inp, dec_tgt)
                for enc_inp, dec_inp, dec_tgt in dataset
            )
            avg_loss = epoch_loss / len(dataset)
            losses.append(avg_loss)

            if print_every > 0 and (epoch + 1) % print_every == 0:
                print(f"  Epoch {epoch+1:>{len(str(epochs))}}/{epochs}"
                      f"  |  avg loss: {avg_loss:.4f}")

        return losses

    # ============================================================
    # Inference
    # ============================================================

    def predict(
        self,
        enc_input: List[np.ndarray],
        sos_vec  : np.ndarray,
        eos_idx  : int,
        max_len  : int = 20,
    ) -> List[int]:
        """
        Encode the input and decode.
        """
        context = self.encoder.forward(enc_input)
        return self.decoder.predict(context, sos_vec, eos_idx, max_len)

    # ============================================================
    # Helper method
    # ============================================================

    def __repr__(self) -> str:
        return (f"Seq2Seq(\n"
                f"  encoder={self.encoder},\n"
                f"  decoder={self.decoder},\n"
                f"  lr={self.lr}\n"
                f")")