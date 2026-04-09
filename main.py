"""
main.py

Protocol
The encoder reads a Caesar-cipher encrypted word (shift +3).
The decoder reconstructs the original plaintext.

Example:
    plaintext  "DOG"  →  encrypted  "GRJ"
    encoder reads "GRJ", decoder outputs "DOG"

Caesar rule:
    encrypt : letter index + 3  (mod 26)   A→D, Z→C
    decrypt : letter index - 3  (mod 26)   D→A, C→Z

Constraints (from lab spec)
- Encoder-Decoder RNN (from rnn_core)
- SGD optimizer, lr = 0.01
- One-hot encoding for all inputs

Vocab
-----
Encoder : A-Z                           →  26 tokens
Decoder : A-Z + '<SOS>' + '<EOS>'       →  28 tokens
"""

import random
import string
import numpy as np

from rnn_core import (
    Vocabulary,
    EncoderRNN,
    DecoderRNN,
    Seq2Seq,
    plot_loss,
    plot_hidden_heatmap,
    save_model,
)


# ============================================================
# Caesar Cipher Helpers
# ============================================================

ALPHABET      = list(string.ascii_uppercase)   # ['A', 'B', ..., 'Z']
CAESAR_SHIFT  = 3


def caesar_encrypt(text, shift=CAESAR_SHIFT):
    """Shift every letter forward by `shift` positions (mod 26)."""
    return ''.join(
        ALPHABET[(ALPHABET.index(c) + shift) % 26]
        for c in text.upper()
    )


def caesar_decrypt(text, shift=CAESAR_SHIFT):
    """Shift every letter backward by `shift` positions (mod 26)."""
    return ''.join(
        ALPHABET[(ALPHABET.index(c) - shift) % 26]
        for c in text.upper()
    )


# ============================================================
# Vocabulary methods
# ============================================================

def build_vocabs():
    """
    Encoder vocab : A-Z             (26 tokens)
    Decoder vocab : A-Z + special   (28 tokens)
    """
    enc_tokens = ALPHABET
    dec_tokens = ALPHABET + ['<SOS>', '<EOS>']
    return Vocabulary(enc_tokens), Vocabulary(dec_tokens)


# ============================================================
# Data generation
# ============================================================

def generate_data(enc_vocab, dec_vocab, n_samples=1200, seq_len=4):
    """
    Generate (enc_input, dec_input, dec_target) triples.

    Example — plaintext "DOGS", shift = 3:
        encrypted      : "GRJV"
        enc_input      : one-hot sequence for ['G','R','J','V']
        dec_input      : one-hot sequence for ['<SOS>','D','O','G']   ← teacher-forced
        dec_target     : index list for      ['D','O','G','S','<EOS>']
    """
    dataset = []

    for _ in range(n_samples):
        plaintext  = ''.join(random.choices(ALPHABET, k=seq_len))
        ciphertext = caesar_encrypt(plaintext)

        enc_input = enc_vocab.encode(list(ciphertext))

        dec_input_tokens  = ['<SOS>'] + list(plaintext)
        dec_target_tokens = list(plaintext) + ['<EOS>']

        dec_input  = dec_vocab.encode(dec_input_tokens)
        dec_target = [dec_vocab.tok2idx[t] for t in dec_target_tokens]

        dataset.append((enc_input, dec_input, dec_target))

    return dataset


# ============================================================
# Evaluation method
# ============================================================

def evaluate(model, test_data, enc_vocab, dec_vocab, n_show=15):
    """
    Run predictions on the test set and report per-example results
    plus overall accuracy.

    Args:
        model     : trained Seq2Seq instance
        test_data : list of (enc_input, dec_input, dec_target) tuples
        enc_vocab : encoder Vocabulary (used to reconstruct cipher string for display)
        dec_vocab : decoder Vocabulary
        n_show    : number of individual predictions to print
    """
    sos_vec = dec_vocab.one_hot('<SOS>')
    eos_idx = dec_vocab.tok2idx['<EOS>']

    print("\n--- Test predictions ---")
    print(f"  {'Encrypted':<12} {'Expected':<12} {'Predicted':<14} {'OK?'}")
    print("  " + "-" * 46)

    for enc_input, _, dec_target in test_data[:n_show]:
        cipher_str = ''.join(
            enc_vocab.idx2tok[int(np.argmax(v))] for v in enc_input
        )
        pred_ids  = model.predict(enc_input, sos_vec, eos_idx, max_len=20)
        pred_str  = ''.join(dec_vocab.decode(pred_ids))
        true_str  = ''.join(
            dec_vocab.idx2tok[t] for t in dec_target
            if t != eos_idx
        )
        mark = "✓" if pred_str == true_str else "✗"
        print(f"  {cipher_str:<12} {true_str:<12} {pred_str:<16} {mark}")

    # Accuracy over the full test set
    n_correct = sum(
        1
        for enc_input, _, dec_target in test_data
        if ''.join(dec_vocab.decode(
               model.predict(enc_input, sos_vec, eos_idx, max_len=20)
           )) == ''.join(
               dec_vocab.idx2tok[t] for t in dec_target
               if t != eos_idx
           )
    )
    pct = 100 * n_correct / len(test_data)
    print(f"\n  Test accuracy: {n_correct}/{len(test_data)}  ({pct:.1f}%)")
    return pct


# ============================================================
# Main methods
# ============================================================

if __name__ == "__main__":

    np.random.seed(42)
    random.seed(42)

    # --- Hyperparameters ---
    HIDDEN_SIZE = 64
    SEQ_LEN     = 4
    EPOCHS      = 50
    LR          = 0.01
    N_TRAIN     = 1000
    N_TEST      = 250

    print("=" * 55)
    print("  Task 3: Broken Typewriter — Encoder-Decoder RNN")
    print(f"  Caesar shift: +{CAESAR_SHIFT}  |  Sequence length: {SEQ_LEN}")
    print("=" * 55)

    # Demonstrate the cipher
    demo_plain  = "DOG"
    demo_cipher = caesar_encrypt(demo_plain)
    print(f"\nCaesar demo:")
    print(f"  plaintext '{demo_plain}'  →  encrypted '{demo_cipher}'")
    print(f"  encrypted '{demo_cipher}'  →  decrypted '{caesar_decrypt(demo_cipher)}'")

    # --- Vocabularies ---
    enc_vocab, dec_vocab = build_vocabs()
    print(f"\nEncoder vocab ({enc_vocab.size} tokens): A-Z")
    print(f"Decoder vocab ({dec_vocab.size} tokens): A-Z + <SOS> + <EOS>")

    # --- Data ---
    all_data   = generate_data(enc_vocab, dec_vocab,
                                n_samples=N_TRAIN + N_TEST,
                                seq_len=SEQ_LEN)
    train_data = all_data[:N_TRAIN]
    test_data  = all_data[N_TRAIN:]

    sample_enc, sample_dec_in, sample_dec_tgt = train_data[0]
    print(f"\nSample pair:")
    print(f"  Encoder input (encrypted) : {[enc_vocab.idx2tok[int(np.argmax(v))] for v in sample_enc]}")
    print(f"  Decoder input (w/ SOS)    : {[dec_vocab.idx2tok[int(np.argmax(v))] for v in sample_dec_in]}")
    print(f"  Decoder target (w/ EOS)   : {dec_vocab.decode(sample_dec_tgt)}")
    print(f"\nTrain: {len(train_data)}  |  Test: {len(test_data)}")

    # --- Model ---
    encoder = EncoderRNN(input_size=enc_vocab.size, hidden_size=HIDDEN_SIZE)
    decoder = DecoderRNN(input_size=dec_vocab.size, hidden_size=HIDDEN_SIZE,
                         output_size=dec_vocab.size)
    model   = Seq2Seq(encoder, decoder, lr=LR)

    print(f"\n{encoder}")
    print(f"{decoder}")

    # --- Train ---
    print(f"\nTraining for {EPOCHS} epochs  (lr={LR}, hidden={HIDDEN_SIZE})...")
    losses = model.train(train_data, epochs=EPOCHS, print_every=10)
    print("Training complete.")

    save_model(encoder, decoder, path="task3_weights.npz")

    # --- Evaluate ---
    evaluate(model, test_data, enc_vocab, dec_vocab, n_show=15)

    # --- Visualize ---
    print("\nGenerating plots...")

    plot_loss(
        losses,
        title="Task 3 (Broken Typewriter) — Loss vs. Epoch",
        save_path="images/task3_loss_curve.png",
    )

    sample_plain  = "DOGS"
    sample_cipher = caesar_encrypt(sample_plain)
    plot_hidden_heatmap(
        encoder,
        enc_vocab.encode(list(sample_cipher)),
        token_labels=list(sample_cipher),
        title=f"Task 3 — Encoder Hidden State  |  input (encrypted): '{sample_cipher}'",
        save_path="images/task3_hidden_heatmap.png",
    )

    print(f"\nExpected decryption: '{sample_cipher}' → '{sample_plain}'")