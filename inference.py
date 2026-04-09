"""
inference.py

Run this AFTER training:
    python task3_broken_typewriter.py   # produces task3_weights.npz
    python task3_inference.py           # loads weights, runs inference

Two modes
1. Batch mode  — predicts on a list of hard-coded encrypted words and prints a table.
2. Interactive — prompts you to type an encrypted word and shows the model's decryption until you type 'quit'.

Usage
    # Batch mode (default):
    python task3_inference.py

    # Interactive mode:
    python task3_inference.py --interactive
"""

import sys
import string
import numpy as np

from rnn_core import Vocabulary, Seq2Seq, load_model


# ============================================================
# Helper Methods
# ============================================================

ALPHABET     = list(string.ascii_uppercase)
CAESAR_SHIFT = 3


def caesar_encrypt(text, shift=CAESAR_SHIFT):
    return ''.join(
        ALPHABET[(ALPHABET.index(c) + shift) % 26]
        for c in text.upper()
    )


def caesar_decrypt(text, shift=CAESAR_SHIFT):
    return ''.join(
        ALPHABET[(ALPHABET.index(c) - shift) % 26]
        for c in text.upper()
    )


# ============================================================
# Vocabulary
# ============================================================

def build_vocabs():
    enc_tokens = ALPHABET
    dec_tokens = ALPHABET + ['<SOS>', '<EOS>']
    return Vocabulary(enc_tokens), Vocabulary(dec_tokens)


# ============================================================
# Inference helpers
# ============================================================

WEIGHTS_PATH = "task3_weights.npz"
HIDDEN_SIZE  = 64


def predict_decryption(model, enc_vocab, dec_vocab, ciphertext: str) -> str:
    """
    Run the model on a single encrypted word and return the predicted plaintext.
    """
    enc_input = enc_vocab.encode(list(ciphertext.upper()))
    sos_vec   = dec_vocab.one_hot('<SOS>')
    eos_idx   = dec_vocab.tok2idx['<EOS>']

    pred_ids = model.predict(enc_input, sos_vec, eos_idx, max_len=20)
    return ''.join(dec_vocab.decode(pred_ids))


def run_batch(model, enc_vocab, dec_vocab):
    """
    Print a prediction table for a fixed set of plaintext/ciphertext pairs.
    The expected plaintext is computed by caesar_decrypt so you can visually
    verify that the model has learned the correct shift.
    """
    plaintexts = [
        "DOGS",
        "CATS",
        "FISH",
        "BIRD",
        "FROG",
        "WOLF",
        "BEAR",
        "DEER",
        "LION",
        "DUCK",
    ]

    print("\n--- Batch inference ---")
    print(f"  {'Encrypted':<12} {'Expected':<12} {'Predicted':<14} {'OK?'}")
    print("  " + "-" * 46)

    n_correct = 0
    for plain in plaintexts:
        cipher    = caesar_encrypt(plain)
        expected  = plain
        predicted = predict_decryption(model, enc_vocab, dec_vocab, cipher)
        mark      = "✓" if predicted == expected else "✗"
        if predicted == expected:
            n_correct += 1
        print(f"  {cipher:<12} {expected:<12} {predicted:<16} {mark}")

    print(f"\n  Accuracy: {n_correct}/{len(plaintexts)}")


def run_interactive(model, enc_vocab, dec_vocab):
    """
    Prompt the user to enter an encrypted word and show the model's decryption.

    Accepts raw ciphertext (e.g. 'GRJ') or plaintext prefixed with 'enc:'
    (e.g. 'enc:DOG') which the script will encrypt first so you can test
    round-trip correctness.

    Type 'quit' or 'exit' to stop.
    """
    seq_len = 4   # model was trained on 4-letter words

    print("\n--- Interactive inference ---")
    print(f"  Enter an encrypted word of exactly {seq_len} uppercase letters,")
    print(f"  e.g. 'GRJV'  (shift +{CAESAR_SHIFT} means G→D, R→O, J→G, V→S).")
    print(f"  Or prefix with 'enc:' to encrypt a plaintext first, e.g. 'enc:DOGS'.")
    print(f"  Type 'quit' to exit.\n")

    while True:
        raw = input("  > ").strip()

        if raw.lower() in ('quit', 'exit', 'q'):
            print("  Goodbye!")
            break

        if raw.lower().startswith('enc:'):
            plaintext = raw[4:].upper()
            if len(plaintext) != seq_len:
                print(f"  Plaintext must be exactly {seq_len} letters. Got {len(plaintext)}.")
                continue
            if not all(c in ALPHABET for c in plaintext):
                print(f"  Plaintext must contain only A-Z letters.")
                continue
            ciphertext = caesar_encrypt(plaintext)
            print(f"  Encrypting '{plaintext}' → '{ciphertext}'")
        else:
            ciphertext = raw.upper()
            plaintext  = None   # unknown; we'll show what the model predicts

        if len(ciphertext) != seq_len:
            print(f"  Input must be exactly {seq_len} letters. Got {len(ciphertext)}.")
            continue
        if not all(c in ALPHABET for c in ciphertext):
            print(f"  Input must contain only A-Z letters.")
            continue

        predicted = predict_decryption(model, enc_vocab, dec_vocab, ciphertext)
        expected  = caesar_decrypt(ciphertext)   # mathematically correct answer
        mark      = "✓" if predicted == expected else "✗"

        print(f"  Encrypted : {ciphertext}")
        print(f"  Predicted : {predicted}")
        print(f"  Correct   : {expected}  {mark}\n")


# ============================================================
# Main calling
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("  Task 3: Broken Typewriter — Inference")
    print("=" * 55)

    # Quick cipher demo so the user understands the shift
    print(f"\n  Caesar shift used: +{CAESAR_SHIFT}")
    print(f"  Demo: 'DOG' → '{caesar_encrypt('DOG')}' → '{caesar_decrypt(caesar_encrypt('DOG'))}'")

    # --- Rebuild vocabularies ---
    enc_vocab, dec_vocab = build_vocabs()

    # --- Load trained weights ---
    encoder, decoder = load_model(
        path        = WEIGHTS_PATH,
        input_size  = enc_vocab.size,
        hidden_size = HIDDEN_SIZE,
        output_size = dec_vocab.size,
    )
    model = Seq2Seq(encoder, decoder)

    # --- Choose mode ---
    if '--interactive' in sys.argv:
        run_interactive(model, enc_vocab, dec_vocab)
    else:
        run_batch(model, enc_vocab, dec_vocab)
        print("\n  Tip: run with --interactive for custom inputs.")