"""
================================================================================
train.py  —  TEACHING THE NETWORK
================================================================================

WHAT THIS FILE DOES
-------------------
This is the script that actually *teaches* the neural network. It downloads the
MNIST dataset (70,000 labelled images of handwritten digits), shows the images
to the model thousands of times, and nudges the model's internal numbers
("weights") until it gets good at recognising digits. At the end it saves those
trained weights to `model.pth`.

You run this ONCE:  `python train.py`
After that, `model.pth` exists and `app.py` just loads it. You never need to
train again unless you change the model or delete `model.pth`.

WHERE THIS FITS IN THE PROJECT
------------------------------
    model.py  ── DigitCNN blueprint ──> train.py ── saves ──> model.pth
                                            |                    |
                                            v                    v
                                     downloads MNIST       used by inference.py

THE TRAINING LOOP — THE MOST IMPORTANT IDEA IN THIS FILE
--------------------------------------------------------
"Training" means repeating this cycle over and over for every batch of images:

    1. FORWARD PASS   — show the model some images, get its guesses (logits).
    2. LOSS           — measure how wrong the guesses are vs. the true labels.
                        A single number: big = bad, small = good.
    3. BACKWARD PASS  — loss.backward() — PyTorch computes, for every weight,
                        "which direction would make the loss smaller?"
                        (these directions are called "gradients").
    4. OPTIMIZER STEP — optimizer.step() — nudge every weight a tiny bit in
                        the direction that reduces the loss.
    5. ZERO GRADIENTS — optimizer.zero_grad() — clear the gradients before the
                        next batch, because PyTorch ADDS them up by default.

One full pass over all 60,000 training images is called an "epoch". We do 5.

KEY PYTORCH IDEAS USED HERE
---------------------------
- Dataset       : an object that knows how to fetch image #i and its label.
- DataLoader    : wraps a Dataset and hands out images in shuffled "batches".
- transform     : a preprocessing pipeline applied to each image as it loads.
- Optimizer     : the algorithm (here Adam) that updates weights from gradients.
- Loss function : CrossEntropyLoss — the standard loss for classification.
- model.train() : puts the model in TRAINING mode (dropout active).
- model.eval()  : puts the model in EVALUATION mode (dropout disabled).
- torch.no_grad(): "don't track gradients" — used when we are not training,
                   to save memory and time.
================================================================================
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitCNN

# MNIST's dataset-wide pixel mean and standard deviation, measured across all
# 60,000 training images. "Normalizing" with these makes the pixel values
# centre around 0 with a consistent spread, which helps the network learn
# faster and more stably. inference.py MUST reuse these exact numbers, or a
# hand-drawn digit will look statistically different from what the model saw
# in training and get misclassified.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# Training hyperparameters — settings we choose, not things the model learns.
BATCH_SIZE = 64       # how many images the model looks at before each update
EPOCHS = 5            # how many full passes over the training set
LEARNING_RATE = 1e-3  # how big each weight nudge is (too big = unstable)

MODEL_PATH = "model.pth"
DATA_DIR = "./data"


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build the train-time and test-time image preprocessing pipelines.

    A `transform` is a function applied to every image as it is loaded. We need
    two different ones:

      - TRAIN transform: includes random augmentation. Each time the model sees
        an image we randomly rotate/shift/scale it slightly, so it effectively
        never sees the exact same image twice. This teaches the model to be
        forgiving of variation — which matters a lot here, because the end user
        will draw wobbly, off-centre digits with a mouse.

      - TEST transform: NO augmentation. When measuring accuracy we want a fair,
        honest, unchanged image — augmenting it would make the score meaningless.

    Returns:
        (train_transform, test_transform).
    """
    train_transform = transforms.Compose(
        [
            # RandomAffine applies a small random geometric distortion:
            #   degrees=10        -> rotate up to +/-10 degrees
            #   translate=(.1,.1) -> shift up to 10% horizontally/vertically
            #   scale=(0.9, 1.1)  -> zoom between 90% and 110%
            transforms.RandomAffine(
                degrees=10,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
            ),
            # ToTensor converts a PIL image into a PyTorch tensor AND rescales
            # pixel values from the 0-255 integer range to a 0.0-1.0 float range.
            transforms.ToTensor(),
            # Normalize shifts/scales those values using the MNIST statistics:
            #   pixel = (pixel - mean) / std
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    return train_transform, test_transform


def train_one_epoch(
    model: DigitCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train the model for a single full pass over the training data.

    Args:
        model:     the network being trained.
        loader:    DataLoader handing out shuffled batches of (images, labels).
        optimizer: the algorithm that updates weights (Adam).
        criterion: the loss function (CrossEntropyLoss).
        device:    "cpu" or "cuda" — where the math runs.

    Returns:
        The average training loss over the epoch (lower = better).
    """
    # Put the model in TRAINING mode. This activates dropout layers. It does
    # not train anything by itself — it just flips a behaviour switch.
    model.train()

    running_loss = 0.0

    # Looping over `loader` yields one batch at a time. `images` is a tensor of
    # shape [64, 1, 28, 28]; `labels` is a tensor of 64 correct digit answers.
    for images, labels in loader:
        # Move this batch onto the same device as the model. The model and its
        # data must live on the same device or PyTorch raises an error.
        images, labels = images.to(device), labels.to(device)

        # STEP 5 (done first each iteration): clear leftover gradients from the
        # previous batch. PyTorch ACCUMULATES gradients by default, so if we
        # forget this, gradients from old batches contaminate the new update.
        optimizer.zero_grad()

        # STEP 1 — FORWARD PASS: run the images through the model. Calling
        # model(images) triggers DigitCNN.forward(). Result: raw logits.
        logits = model(images)

        # STEP 2 — LOSS: compare the model's logits to the true labels and
        # produce a single number measuring how wrong it was.
        loss = criterion(logits, labels)

        # STEP 3 — BACKWARD PASS: this is the heart of learning. PyTorch walks
        # backwards through every operation that produced `loss` and computes a
        # gradient for every weight — "to reduce loss, move this weight which
        # way and by how much". The gradients are stored on the weights.
        loss.backward()

        # STEP 4 — OPTIMIZER STEP: actually nudge every weight using the
        # gradients computed above. After this line the model is slightly better.
        optimizer.step()

        # loss is a tensor; .item() pulls out the plain Python float inside it.
        running_loss += loss.item()

    return running_loss / len(loader)


@torch.no_grad()  # decorator: disables gradient tracking for this whole function
def evaluate(model: DigitCNN, loader: DataLoader, device: torch.device) -> float:
    """Measure how accurate the model is on a dataset.

    We are not training here — just checking — so two things differ from
    train_one_epoch:
      - @torch.no_grad() turns off gradient bookkeeping. We will not call
        .backward(), so tracking gradients would just waste memory and time.
      - model.eval() disables dropout, giving stable, deterministic output.

    Returns:
        Accuracy as a fraction in [0, 1] (e.g. 0.99 = 99% correct).
    """
    model.eval()  # EVALUATION mode: dropout off

    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)

        # logits has shape [batch, 10]. argmax(dim=1) finds, for each image,
        # the index (0-9) of the highest score — i.e. the predicted digit.
        predictions = logits.argmax(dim=1)

        # (predictions == labels) is a tensor of True/False. Summing it counts
        # the True values; .item() converts that count to a plain int.
        correct += (predictions == labels).sum().item()
        total += labels.size(0)  # size(0) = number of images in this batch

    return correct / total


def main() -> None:
    """Download MNIST, run the training loop, and save the trained weights."""
    # Pick the device. CUDA (an NVIDIA GPU) is much faster, but this model is
    # tiny so plain CPU finishes in a few minutes — totally fine.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_transform, test_transform = build_transforms()

    # datasets.MNIST downloads the data into DATA_DIR the first time, then
    # reuses the local copy. train=True/False picks the 60k training images or
    # the 10k held-out test images. The transform is applied to each image.
    train_dataset = datasets.MNIST(
        DATA_DIR, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.MNIST(
        DATA_DIR, train=False, download=True, transform=test_transform
    )

    # A DataLoader batches the dataset and (for training) shuffles it so the
    # model does not see the digits in the same order every epoch.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Create the model from the blueprint in model.py and move it to the device.
    model = DigitCNN().to(device)

    # The optimizer needs to know WHICH numbers it is allowed to update:
    # model.parameters() hands it every learnable weight in the network.
    # Adam is a popular, robust optimizer that adapts the step size per weight.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # CrossEntropyLoss is the standard loss for "pick one of N classes". It
    # internally applies softmax to the logits, so we feed it RAW logits.
    criterion = nn.CrossEntropyLoss()

    # The actual training: repeat the full loop EPOCHS times. Accuracy should
    # climb each epoch as the weights improve.
    for epoch in range(1, EPOCHS + 1):
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        accuracy = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch}/{EPOCHS}  "
            f"loss={avg_loss:.4f}  test_accuracy={accuracy * 100:.2f}%"
        )

    # Save the result. model.state_dict() is a dictionary of just the learned
    # numbers (weights) — not the Python code. This is the recommended way to
    # persist a model: small, portable, and code-version independent.
    # inference.py rebuilds a fresh DigitCNN and pours these numbers back in.
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nDone. Weights saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
