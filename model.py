"""
================================================================================
model.py  —  THE NEURAL NETWORK DEFINITION
================================================================================

WHAT THIS FILE DOES
-------------------
This file defines the *shape* of the neural network — the layers, how many of
them, and how data flows through them. It does NOT train the network and it
does NOT make predictions. It is purely the blueprint.

Think of it like a class definition for a car: this file describes the engine
and the wheels, but it doesn't drive anywhere. `train.py` does the driving
(teaching), and `inference.py` uses the trained car (predicting).

WHERE THIS FITS IN THE PROJECT
------------------------------
    model.py   ── defines DigitCNN ──┐
                                     ├──> train.py     creates a DigitCNN,
                                     │                 teaches it, saves weights
                                     └──> inference.py creates a DigitCNN,
                                                       loads weights, predicts

FLOW OF DATA THROUGH THE NETWORK (what forward() does)
------------------------------------------------------
    input image          [batch, 1, 28, 28]   1 channel = grayscale
        |
        v  conv1 + ReLU   [batch, 32, 26, 26]  finds 32 simple features
        |
        v  conv2 + ReLU   [batch, 64, 24, 24]  finds 64 richer features
        |
        v  max-pool 2x2   [batch, 64, 12, 12]  shrinks image, keeps strongest
        |
        v  dropout        (same shape)         randomly drops values in training
        |
        v  flatten        [batch, 9216]        9216 = 64 * 12 * 12
        |
        v  fc1 + ReLU     [batch, 128]         squeezes down to 128 numbers
        |
        v  dropout        (same shape)
        |
        v  fc2            [batch, 10]          one score per digit 0-9
        |
        v
    output "logits"      [batch, 10]

KEY PYTORCH IDEAS USED HERE
---------------------------
- nn.Module: the base class for every model. Subclassing it gives us automatic
  parameter tracking, .to(device), .train()/.eval() switching, and saving.
- "Layers" (nn.Conv2d, nn.Linear) are themselves nn.Modules that hold the
  learnable numbers (weights). We create them in __init__ and *use* them in
  forward().
- A "tensor" is PyTorch's version of a NumPy array — an N-dimensional grid of
  numbers — but it also remembers how it was computed so gradients can flow
  backward during training.
================================================================================
"""

import torch.nn as nn  # the "neural network" toolbox: layers, loss functions
import torch.nn.functional as F  # stateless operations: relu, max_pool, etc.
from torch import Tensor  # the type of every chunk of data flowing through


class DigitCNN(nn.Module):
    """A small Convolutional Neural Network (CNN) for 28x28 grayscale digits.

    Subclassing `nn.Module` is what makes this a real PyTorch model. By
    inheriting from it, PyTorch automatically:
      - discovers every layer we assign to `self` (so it knows what to train),
      - lets us move the whole model to CPU/GPU with `.to(device)`,
      - lets us switch between training and evaluation behaviour with
        `.train()` and `.eval()`,
      - lets us save/load all the learned numbers with `state_dict()`.

    The architecture is deliberately tiny. MNIST is an easy dataset, so two
    convolutional layers followed by two fully-connected layers comfortably
    reach ~99% test accuracy after a few minutes of CPU training.
    """

    def __init__(self) -> None:
        # super().__init__() runs nn.Module's own setup. This MUST be called
        # before assigning any layers, otherwise PyTorch's machinery that
        # tracks parameters is not initialised and assigning layers will fail.
        super().__init__()

        # ---- CONVOLUTIONAL LAYERS ----------------------------------------
        # A Conv2d layer slides small (here 3x3) filters across the image
        # looking for visual patterns. It is the core building block of a CNN.
        #   - in_channels:  how many "layers deep" the incoming data is.
        #                   The raw image is grayscale, so 1 channel.
        #   - out_channels: how many different filters to learn. 32 filters =
        #                   32 different feature detectors = 32 output channels.
        #   - kernel_size:  the filter is 3x3 pixels.
        # With no padding, a 3x3 conv shaves 2 pixels off each dimension:
        #   28x28 -> conv1 -> 26x26 -> conv2 -> 24x24
        # The layer itself holds learnable weights (the filter values); those
        # numbers start random and are adjusted during training.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)

        # ---- DROPOUT LAYERS ----------------------------------------------
        # Dropout randomly sets a fraction of values to zero *during training
        # only*. This stops the network from over-relying on any single path,
        # which reduces overfitting (memorising the training set instead of
        # learning general patterns). The number is the drop probability.
        # IMPORTANT: dropout is automatically disabled when the model is in
        # .eval() mode — that is why inference must always call model.eval().
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # ---- FULLY-CONNECTED (LINEAR) LAYERS -----------------------------
        # A Linear layer connects every input number to every output number.
        # It is the classic "neuron layer". It also holds learnable weights.
        #   - fc1 takes the 9216 flattened features and squeezes them to 128.
        #   - fc2 takes those 128 and produces 10 scores (one per digit).
        # Where does 9216 come from? After conv2 + max-pool the data is
        # 64 channels of 12x12 pixels: 64 * 12 * 12 = 9216.
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: Tensor) -> Tensor:
        """Define how input data flows through the layers to produce output.

        You never call `forward()` directly. Instead you call the model like a
        function — `model(x)` — and PyTorch routes that to `forward()` after
        doing some bookkeeping (this is why we subclass nn.Module).

        Args:
            x: Input batch, a tensor of shape [batch, 1, 28, 28].
               "batch" is how many images at once; the rest is 1 grayscale
               channel of 28x28 pixels.

        Returns:
            Raw scores ("logits") of shape [batch, 10]. We return logits, NOT
            probabilities, because:
              - the training loss function (CrossEntropyLoss) wants raw logits,
              - inference applies its own softmax to turn them into percentages.
        """
        # F.relu is the activation function. It replaces every negative number
        # with 0 and leaves positives unchanged. Without a non-linear step like
        # this, stacking layers would collapse into one big linear layer and
        # the network could not learn curves, loops, and other complex shapes.
        x = F.relu(self.conv1(x))  # [batch, 1, 28, 28]  -> [batch, 32, 26, 26]
        x = F.relu(self.conv2(x))  # [batch, 32, 26, 26] -> [batch, 64, 24, 24]

        # Max-pooling slides a 2x2 window and keeps only the largest value in
        # each window. It halves the width and height, which (a) shrinks the
        # data so later layers are cheaper, and (b) makes the network slightly
        # less sensitive to exactly where a feature appeared.
        x = F.max_pool2d(x, kernel_size=2)  # [batch, 64, 24, 24] -> [.., 12, 12]

        # Apply dropout (only actually drops values when model is in training
        # mode; in eval mode this line is a harmless pass-through).
        x = self.dropout1(x)

        # Flatten turns the multi-dimensional feature map into one long vector
        # per image, because Linear layers expect a flat list of numbers.
        # start_dim=1 means "keep dimension 0 (the batch) intact, flatten the
        # rest": [batch, 64, 12, 12] -> [batch, 9216].
        x = x.flatten(start_dim=1)

        x = F.relu(self.fc1(x))  # [batch, 9216] -> [batch, 128]
        x = self.dropout2(x)
        x = self.fc2(x)          # [batch, 128]  -> [batch, 10]

        # These 10 numbers are the logits. The highest one is the model's
        # predicted digit. They are not yet probabilities — that conversion
        # happens later with softmax.
        return x
