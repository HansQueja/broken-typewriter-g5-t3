# Broken Typewriter
#### Machine Translation: Group 5's Task 3 Laboratory

**Task:** The encoder reads encrypted text produced by a Caesar shift, and the decoder reconstructs the original word. Example: encrypted G-R-J corresponds to original D-O-G. This task has higher dimensionality because the vocabulary uses the alphabet A–Z. 

**Procedure**
- Generate encrypted words using a fixed Caesar shift;
- Train the model to reconstruct the original words;
- Test on new encrypted words;
- Observe if the model learns the shift relationship.

**Deliverables**
- Source code;
- Sample training and test outputs;
- Loss vs. Iteration graph;
- Hidden-state heatmap;
- Short discussion of results

---

## Structure of Repository
The repository is segmented by two main things:
1. RNN Core - contains the general architecture that we can use for tasks and;
2. Task-Dependent Runnable - contains the vocabulary that is needed for the task (in this case, the broken typewriter task).

Here's the folder structure detailing the purpose of each file:

```
rnn_core/
├── __init__.py       ← single import point for everything
├── checkpoint.py     ← loads model weights for inference
├── utils.py          ← softmax, tanh_deriv, clip_grad
├── vocabulary.py     ← Vocabulary class
├── encoder.py        ← EncoderRNN (forward, backward, update)
├── decoder.py        ← DecoderRNN (forward, backward, update, predict)
├── seq2seq.py        ← Seq2Seq wrapper (train_step, train, predict)
└── visualization.py  ← plot_loss, plot_hidden_heatmap

main.py               ← handles the main task
inference.py          ← allows to test model's functionality
```

---

## Training Details
The model was trained given the following parameters:

```
HIDDEN_SIZE = 64
EPOCHS      = 50
LR          = 0.01 (compliant witht he limitations)
N_TRAIN     = 1000 (number of training dataset)
N_TEST      = 250  (number of test dataset)
```

The following details the Loss vs. Epoch graph of the task in 1000 epochs time:

![Loss vs. Epoch](images/task3_loss_curve.png)
Figure 1. The Loss vs. Epoch graph of the training shows significant drops at epoch ~5, without significant changes until 50.

The following are command line logs from the training:
```
=======================================================
  Task 3: Broken Typewriter — Encoder-Decoder RNN
  Caesar shift: +3  |  Sequence length: 4
=======================================================

Caesar demo:
  plaintext 'DOG'  →  encrypted 'GRJ'
  encrypted 'GRJ'  →  decrypted 'DOG'

Encoder vocab (26 tokens): A-Z
Decoder vocab (28 tokens): A-Z + <SOS> + <EOS>

Sample pair:
  Encoder input (encrypted) : ['T', 'D', 'K', 'I']
  Decoder input (w/ SOS)    : ['<SOS>', 'Q', 'A', 'H', 'F']
  Decoder target (w/ EOS)   : ['Q', 'A', 'H', 'F', '<EOS>']

Train: 1000  |  Test: 250

EncoderRNN(input_size=26, hidden_size=64, params=5,824)
DecoderRNN(input_size=28, hidden_size=64, output_size=28, params=7,772)

Training for 50 epochs  (lr=0.01, hidden=64)...
  Epoch 10/50  |  avg loss: 0.0529
  Epoch 20/50  |  avg loss: 0.0211
  Epoch 30/50  |  avg loss: 0.0132
  Epoch 40/50  |  avg loss: 0.0095
  Epoch 50/50  |  avg loss: 0.0075
Training complete.
  Model saved → task3_weights.npz
```

We also had a hidden-state heatmap showing how each hidden state acts with the tahn activation, but will later be discussed in the analysis question segment.

---

## Inference Details

The following are inferences performed using the trained model:
```
--- Test predictions ---
  Encrypted    Expected     Predicted      OK?
  ----------------------------------------------
  GPGS         DMDP         DMDP             ✓
  YAXT         VXUQ         VXUQ             ✓
  QMEQ         NJBN         NJBN             ✓
  IXXM         FUUJ         FUUJ             ✓
  SWWV         PTTS         PTTS             ✓
  FGPJ         CDMG         CDMG             ✓
  ZKZN         WHWK         WHWK             ✓
  HVXS         ESUP         ESUP             ✓
  GDUU         DARR         DARR             ✓
  LMHT         IJEQ         IJEQ             ✓
  JZOM         GWLJ         GWLJ             ✓
  KUWN         HRTK         HRTK             ✓
  XPMR         UMJO         UMJO             ✓
  JKLV         GHIS         GHIS             ✓
  WZUW         TWRT         TWRT             ✓

  Test accuracy: 248/250  (99.2%)

Generating plots...
  Saved loss curve → images/task3_loss_curve.png
  Saved heatmap → images/task3_hidden_heatmap.png

Expected decryption: 'GRJV' → 'DOGS'
```

We can also perform an interactive test of our model using the `--inference` argument.
```
=======================================================
  Task 3: Broken Typewriter — Inference
=======================================================

  Caesar shift used: +3
  Demo: 'DOG' → 'GRJ' → 'DOG'
  Model loaded ← task3_weights.npz
  EncoderRNN(input_size=26, hidden_size=64, params=5,824)
  DecoderRNN(input_size=28, hidden_size=64, output_size=28, params=7,772)

--- Interactive inference ---
  Enter an encrypted word of exactly 4 uppercase letters,
  e.g. 'GRJV'  (shift +3 means G→D, R→O, J→G, V→S).
  Or prefix with 'enc:' to encrypt a plaintext first, e.g. 'enc:DOGS'.
  Type 'quit' to exit.

  > ABCD
  Encrypted : ABCD
  Predicted : XYZA
  Correct   : XYZA  ✓

  > EFGH
  Encrypted : EFGH
  Predicted : BCDE
  Correct   : BCDE  ✓

  > ZZZZ
  Encrypted : ZZZZ
  Predicted : WWWW
  Correct   : WWWW  ✓

  > quit
  Goodbye!
```

---

## Analysis Questions

##### 1. Did the model produce the correct output on test examples?

Yes it did! The training shows that the model got to understand the setup easily as it got all the inference tests correctly.

##### 2. How fast did the loss decrease?

We initially tested the model with 100 epochs, but we immediately saw a drop in the first ~5 epochs and so we reduced it to at least until 50 for leeway.

##### 3. What patterns appeared in the hidden-state heatmap?

The following is the hidden-state heatmap for a specific example:

![Loss vs. Epoch](images/task3_hidden_heatmap.png)
Figure 2. Encoder Hidden State valules for each time step, showing how their tahn activation values change. 

Compared to task 2's hidden heatmap, the change of tahn activation values for each time step aren't as drastic as it is continuously taking the characters in the input and is taking that into consideration with its result. But we can observe that each time step makes the values of the hidden states more leaning on the extremes.

##### 4. What does the result suggest about the strengths and limits of Encoder-Decoder RNNs?

The Encoder-Decoder RNN in this situation was pretty helpful in taking the pattern of the Caesar cipher. This setup would be beneficial for more complex problems, as a general RNN would probably be able to perform adequately in this task. 

In general, the Encoder-Decoder RNN in this task was very powerful for the problem at hand.