"""
rnn_core/visualization.py

Allows us to visualize the training loss 
and heatmap of hidden states
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional

from .encoder import EncoderRNN


def plot_loss(
    losses    : List[float],
    title     : str = "Loss vs. Epoch",
    save_path : str = "loss_curve.png",
) -> None:
    """
    Plot average cross-entropy loss per epoch.
    """
    plt.figure(figsize=(8, 4))
    plt.plot(losses, linewidth=1.5, color='steelblue')
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Average Cross-Entropy Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved loss curve → {save_path}")


def plot_hidden_heatmap(
    encoder      : EncoderRNN,
    enc_input    : List[np.ndarray],
    token_labels : Optional[List[str]] = None,
    title        : str = "Encoder Hidden State Heatmap",
    save_path    : str = "hidden_heatmap.png",
) -> None:
    """
    Visualise how the encoder's hidden state evolves as it reads each token.
    """
    encoder.forward(enc_input)

    # Stack h_1 … h_T into a 2D matrix (hidden_size × T)
    # cache_hiddens[0] is h_0 (all zeros), so we skip it
    hidden_matrix = np.hstack(encoder.cache_hiddens[1:])

    n_steps = hidden_matrix.shape[1]
    fig_width = max(6, n_steps * 0.9)

    plt.figure(figsize=(fig_width, 5))
    im = plt.imshow(hidden_matrix, aspect='auto', cmap='RdBu', vmin=-1, vmax=1)
    plt.colorbar(im, label="Tanh activation")
    plt.title(title)
    plt.xlabel("Time step (input token)")
    plt.ylabel("Hidden unit index")

    if token_labels is not None:
        if len(token_labels) == n_steps:
            plt.xticks(range(n_steps), token_labels, fontsize=11)
        else:
            print(f"  Warning: token_labels length ({len(token_labels)}) "
                  f"does not match number of steps ({n_steps}). Labels skipped.")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved heatmap → {save_path}")