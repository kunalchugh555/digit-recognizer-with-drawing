# MNIST Digit Recognizer with Drawing UI

A standalone desktop app: draw a digit with your mouse and a trained neural network predicts what you wrote.

## What it does

A small PyTorch CNN is trained on the MNIST handwritten-digit dataset. A Tkinter window gives you a black canvas to draw on; clicking **Submit** preprocesses your drawing to match MNIST's format, runs it through the model, and displays the predicted digit along with confidence scores for all ten digits.

## Setup

Requires Python 3.10+.

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

Train the model once (downloads MNIST automatically, takes a few minutes on CPU):

```bash
python train.py
```

This produces `model.pth`. Then launch the app:

```bash
python app.py
```

Draw a digit, click **Submit** to see the prediction, **Clear** to start over.

## How it works

A convolutional neural network (2 conv layers + 2 fully-connected layers) is trained on MNIST, reaching ~99% test accuracy. When you draw a digit, the app does not feed your raw drawing to the model directly — it first **preprocesses** it to look like an MNIST sample: cropping to the digit, scaling it into a 20×20 box centered in a 28×28 frame, recentering by center of mass, and normalizing the pixel values. The model then outputs a probability for each of the ten digits, and the highest one is shown as the prediction.

## Known limitations

Mouse-drawn digits do **not** perfectly match MNIST's distribution — MNIST samples are scans of pen-on-paper writing, with their own stroke thickness, scale, and centering conventions. This mismatch is exactly why the preprocessing pipeline in `inference.py` exists and matters: it reshapes your drawing to resemble the training data. If predictions feel off, the cause is almost always a preprocessing mismatch rather than the model itself. Unusual handwriting styles (e.g. a 7 with a crossbar, a closed-loop 4) may still be misclassified.

## License

MIT — see [LICENSE](LICENSE).
