"""
================================================================================
inference.py  —  PREPROCESSING A DRAWING + MAKING A PREDICTION
================================================================================

WHAT THIS FILE DOES
-------------------
This file takes the user's mouse-drawn picture and answers: "which digit is
this?" It has two jobs:

  1. PREPROCESS  — reshape the raw drawing so it looks like an MNIST image.
  2. PREDICT     — load the trained model and run the image through it.

THE COUNTER-INTUITIVE LESSON OF THIS PROJECT
--------------------------------------------
The neural network is the *easy* part. The HARD part is preprocessing. A model
trained on MNIST has only ever seen MNIST-style images: white digit on black,
tightly cropped, sized into a 20x20 box inside a 28x28 frame, and centred by
"center of mass". If we hand it a raw 280x280 mouse scribble, it will guess
badly — not because the model is bad, but because the input looks nothing like
its training data. So most of this file is image plumbing, not deep learning.

WHERE THIS FITS IN THE PROJECT
------------------------------
    app.py  ── gives a PIL drawing ──> inference.py ── returns (digit, scores)
                                            |
                                            +── loads model.pth (trained by train.py)
                                            +── rebuilds DigitCNN from model.py

THE PREPROCESSING PIPELINE (what preprocess() does, step by step)
-----------------------------------------------------------------
    raw drawing (any size, white-on-black)
        |
        v  to grayscale numpy array
        v  auto-invert if it's black-on-white
        v  crop to the digit's bounding box      (_crop_to_digit)
        v  resize so the long side is 20px        (_resize_keep_aspect)
        v  paste centred into a 28x28 black frame
        v  shift so center-of-mass is dead centre (_center_by_mass)
        v  scale pixels to 0-1, then normalize with MNIST mean/std
        v  add batch + channel dims
        v
    tensor of shape [1, 1, 28, 28]  -->  ready for the model

KEY PYTORCH IDEAS USED HERE
---------------------------
- A "tensor" is the data type the model eats. We build a NumPy array first
  (easy image math) then convert it with torch.from_numpy().
- Shape [1, 1, 28, 28] means: 1 image, 1 grayscale channel, 28x28 pixels.
  The model ALWAYS expects a batch dimension, even for a single image.
- torch.load + load_state_dict: rebuild a model from saved weights.
- model.eval(): switch off dropout so predictions are stable.
- torch.no_grad(): we are predicting, not training, so skip gradient tracking.
- softmax: turns the model's raw scores ("logits") into probabilities that
  add up to 100%, so we can show a confidence per digit.
================================================================================
"""

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch import Tensor

from model import DigitCNN

# Must match the normalization used in train.py — see the long note there.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

MODEL_PATH = "model.pth"

# MNIST convention: the digit occupies a 20x20 region inside the 28x28 image,
# leaving a 4px border all around. We replicate that exactly.
DIGIT_BOX = 20
IMAGE_SIZE = 28


def load_model(model_path: str = MODEL_PATH) -> DigitCNN:
    """Rebuild the trained network from the weights saved by train.py.

    Saving/loading in PyTorch is a two-part dance:
      - train.py saved ONLY the numbers (the "state_dict"), not the code.
      - here we recreate the code structure (DigitCNN) and pour the numbers in.
    The structure and the saved numbers must match exactly.

    Args:
        model_path: path to the saved state_dict file.

    Returns:
        A DigitCNN with trained weights, in eval mode, ready to predict.

    Raises:
        FileNotFoundError: if model.pth is missing (user must run train.py).
    """
    # Step 1: build a fresh model with random weights, from the model.py blueprint.
    model = DigitCNN()

    # Step 2: load the dictionary of trained numbers from disk.
    #   map_location="cpu" -> load onto CPU even if trained on a GPU.
    #   weights_only=True  -> safe mode: only load plain tensors, never run
    #                         arbitrary code embedded in the file.
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

    # Step 3: copy those trained numbers into our fresh model, replacing the
    # random ones. Now the model actually knows how to recognise digits.
    model.load_state_dict(state_dict)

    # Step 4: switch to evaluation mode. This disables dropout so the model
    # gives the same answer every time for the same input. NEVER predict in
    # train() mode.
    model.eval()
    return model


def _crop_to_digit(gray: np.ndarray) -> np.ndarray | None:
    """Crop a grayscale array down to the tight bounding box of the drawing.

    MNIST digits are tightly cropped. A mouse drawing usually has lots of empty
    black space around it, so we trim that away first.

    Args:
        gray: 2D NumPy array — a white digit (high values) on black (zeros).

    Returns:
        The cropped region, or None if the canvas was blank.
    """
    # np.any(..., axis=1) checks each ROW: "does this row contain any ink?"
    # The > 20 threshold ignores faint near-black antialiasing pixels.
    rows = np.any(gray > 20, axis=1)
    cols = np.any(gray > 20, axis=0)

    # If no row (or no column) has ink, nothing was drawn.
    if not rows.any() or not cols.any():
        return None

    # np.where(rows)[0] gives the indices of rows that DO have ink.
    # [[0, -1]] picks the first and last of those — the top and bottom edges.
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]

    # Slice the array to just that box (+1 because slicing is end-exclusive).
    return gray[top : bottom + 1, left : right + 1]


def _resize_keep_aspect(digit: np.ndarray) -> np.ndarray:
    """Resize a cropped digit so its longer side is exactly DIGIT_BOX (20) px.

    We keep the aspect ratio (do not stretch). A stretched '1' could end up
    looking like a '7' to the model, so distortion is dangerous here.
    """
    height, width = digit.shape

    # Scale factor that makes the LONGER side equal 20px.
    scale = DIGIT_BOX / max(height, width)

    # New (width, height) — PIL wants (width, height) order. max(1, ...) guards
    # against rounding a tiny dimension down to 0, which PIL would reject.
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))

    # PIL's LANCZOS is a high-quality resampling filter; it keeps strokes
    # smooth when shrinking the image.
    resized = Image.fromarray(digit).resize(new_size, Image.LANCZOS)
    return np.array(resized)


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """Shift the digit so its 'center of mass' sits in the middle of the image.

    MNIST digits are centred by center of mass, NOT by bounding box. Center of
    mass is the average position of all the "ink", weighted by brightness. For
    a digit like '7', most ink is in the top half, so mass-centring nudges it
    downward. Matching this exactly is a big part of why predictions are good.
    """
    # scipy computes the (row, col) center of mass of the bright pixels.
    com = ndimage.center_of_mass(canvas)

    # A fully blank image has no center of mass (returns NaN) — skip shifting.
    if np.isnan(com).any():
        return canvas

    center = IMAGE_SIZE / 2.0  # 14.0 — the middle of a 28x28 image

    # How far, and which way, to move the digit so its mass lands at the centre.
    shift = (center - com[0], center - com[1])

    # ndimage.shift moves the whole image. order=1 = smooth linear interpolation;
    # mode="constant", cval=0.0 = fill any newly-exposed edge with black.
    return ndimage.shift(canvas, shift, order=1, mode="constant", cval=0.0)


def preprocess(image: Image.Image) -> Tensor:
    """Turn a raw drawing into a normalized [1, 1, 28, 28] tensor for the model.

    This runs the full pipeline described in the header of this file.

    Args:
        image: a PIL image of any size containing the user's drawing.
               Expected white-on-black (our canvas draws that way), but
               black-on-white input is auto-detected and inverted.

    Returns:
        A float32 tensor of shape [1, 1, 28, 28], normalized for the model.
        A blank drawing yields an all-zero (post-normalization) tensor.
    """
    # Convert to grayscale ("L" mode = one luminance channel) and then to a
    # NumPy array of floats so we can do pixel math freely. Values are 0-255.
    gray = np.array(image.convert("L"), dtype=np.float32)

    # Auto-invert if the drawing is dark-on-light. MNIST is light-on-dark, so
    # we sample the four corners: bright corners => white background => invert.
    corners = [gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]]
    if np.mean(corners) > 127:
        gray = 255.0 - gray  # flips black<->white

    digit = _crop_to_digit(gray)

    if digit is None:
        # Blank canvas: feed an all-black image so the app still returns
        # something instead of crashing. The confidences will be meaningless.
        canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    else:
        resized = _resize_keep_aspect(digit)

        # Make a 28x28 black frame and paste the resized digit in its centre.
        canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        h, w = resized.shape
        top = (IMAGE_SIZE - h) // 2
        left = (IMAGE_SIZE - w) // 2
        canvas[top : top + h, left : left + w] = resized

        # Fine-tune the position using center of mass.
        canvas = _center_by_mass(canvas)

    # ---- NORMALIZATION: make the image statistically match training data ----
    # First squash pixel values from 0-255 down to 0.0-1.0 (what ToTensor did
    # during training)...
    canvas = canvas / 255.0
    # ...then apply the SAME mean/std normalization train.py used. Skipping
    # this, or using different numbers, is the #1 cause of bad predictions.
    canvas = (canvas - MNIST_MEAN) / MNIST_STD

    # ---- TURN THE NUMPY ARRAY INTO A MODEL-READY TENSOR ----
    # torch.from_numpy shares memory with the array; .float() ensures float32.
    tensor = torch.from_numpy(canvas).float()

    # The array is shape [28, 28]. The model expects [batch, channel, H, W].
    # unsqueeze(0) inserts a size-1 dimension at the front:
    #   [28, 28] -> [1, 28, 28] -> [1, 1, 28, 28]
    # First unsqueeze adds the channel dim, second adds the batch dim.
    return tensor.unsqueeze(0).unsqueeze(0)


@torch.no_grad()  # we are predicting, not training — skip all gradient tracking
def predict(model: DigitCNN, image: Image.Image) -> tuple[int, list[float]]:
    """Predict which digit a drawing shows.

    Args:
        model: a DigitCNN already loaded via load_model() (in eval mode).
        image: the user's drawing as a PIL image.

    Returns:
        (predicted_digit, confidences) where:
          - predicted_digit is an int 0-9,
          - confidences is a list of 10 probabilities (one per digit) that
            sum to 1.0.
    """
    # Run the drawing through the full preprocessing pipeline.
    tensor = preprocess(image)

    # Forward pass: feed the tensor to the model, get raw logits of shape
    # [1, 10] — one score per digit, for our single image.
    logits = model(tensor)

    # softmax converts those raw scores into a probability distribution: every
    # value becomes 0-1 and the 10 values add up to 1. dim=1 means "do it
    # across the 10-digit dimension". squeeze(0) drops the size-1 batch dim,
    # leaving a flat tensor of 10 probabilities.
    probabilities = torch.softmax(logits, dim=1).squeeze(0)

    # argmax finds the index of the largest probability — the winning digit.
    # .item() converts the single-element tensor to a plain Python int.
    predicted_digit = int(probabilities.argmax().item())

    # .tolist() converts the tensor into an ordinary Python list of floats.
    confidences = probabilities.tolist()
    return predicted_digit, confidences
