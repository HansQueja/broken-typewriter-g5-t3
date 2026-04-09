"""
rnn_core/checkpoint.py

Save and load trained model weights using NumPy's .npz format.
"""

import numpy as np

from .encoder import EncoderRNN
from .decoder import DecoderRNN


def save_model(
    encoder  : EncoderRNN,
    decoder  : DecoderRNN,
    path     : str = "model_weights.npz",
) -> None:
    """
    Save all trainable weights from encoder and decoder to a .npz file.
    """
    np.savez(
        path,
        # Encoder weights
        enc_Wxh = encoder.Wxh,
        enc_Whh = encoder.Whh,
        enc_bh  = encoder.bh,
        # Decoder weights
        dec_Wxh = decoder.Wxh,
        dec_Whh = decoder.Whh,
        dec_Why = decoder.Why,
        dec_bh  = decoder.bh,
        dec_by  = decoder.by,
    )
    print(f"  Model saved → {path}")


def load_model(
    path        : str,
    input_size  : int,
    hidden_size : int,
    output_size : int,
) -> tuple:
    """
    Restore encoder and decoder weights from a saved .npz file.
    """
    data = np.load(path)

    encoder     = EncoderRNN(input_size=input_size, hidden_size=hidden_size)
    encoder.Wxh = data['enc_Wxh']
    encoder.Whh = data['enc_Whh']
    encoder.bh  = data['enc_bh']

    decoder     = DecoderRNN(input_size=output_size, hidden_size=hidden_size,
                             output_size=output_size)
    decoder.Wxh = data['dec_Wxh']
    decoder.Whh = data['dec_Whh']
    decoder.Why = data['dec_Why']
    decoder.bh  = data['dec_bh']
    decoder.by  = data['dec_by']

    print(f"  Model loaded ← {path}")
    print(f"  {encoder}")
    print(f"  {decoder}")

    return encoder, decoder