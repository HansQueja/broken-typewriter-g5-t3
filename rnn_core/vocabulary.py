"""
rnn_core/vocabulary.py
Maps tokens <-> indices and produces one-hot column vectors.
"""

import numpy as np
from typing import List


class Vocabulary:
    """
    Mapping between tokens and integer indices,
    with built-in one-hot encoding.

    Attributes
    ----------
    tokens   : list of all tokens in vocabulary order
    tok2idx  : dict mapping token -> index
    idx2tok  : dict mapping index -> token
    size     : number of tokens (= one-hot vector length)
    """

    def __init__(self, tokens: List[str]) -> None:
        self.tokens  = list(tokens)
        self.tok2idx = {t: i for i, t in enumerate(self.tokens)}
        self.idx2tok = {i: t for i, t in enumerate(self.tokens)}
        self.size    = len(self.tokens)

    # ============================================================
    # One-hot helpers
    # ============================================================

    def one_hot(self, token: str) -> np.ndarray:
        """
        Return a one-hot column vector for a single token.
        """
        v = np.zeros((self.size, 1))
        v[self.tok2idx[token]] = 1.0
        return v

    def one_hot_idx(self, idx: int) -> np.ndarray:
        """
        Return a one-hot column vector for a token index.

        Useful when you have a predicted index and need to feed it
        back into the decoder as a vector.
        """
        v = np.zeros((self.size, 1))
        v[idx] = 1.0
        return v

    # ============================================================
    # Sequence helpers
    # ============================================================

    def encode(self, sequence: List[str]) -> List[np.ndarray]:
        """
        Encode a list of tokens as a list of one-hot column vectors.
        """
        return [self.one_hot(t) for t in sequence]

    def decode(self, indices: List[int]) -> List[str]:
        """
        Decode a list of integer indices back to tokens.
        """
        return [self.idx2tok[i] for i in indices]

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        preview = self.tokens[:6]
        suffix  = '…' if self.size > 6 else ''
        return f"Vocabulary(size={self.size}, tokens={preview}{suffix})"