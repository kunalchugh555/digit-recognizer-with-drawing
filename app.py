"""
================================================================================
app.py  —  THE DESKTOP APP (DRAWING WINDOW + BUTTONS)
================================================================================

WHAT THIS FILE DOES
-------------------
This is the program the user actually runs and clicks around in. It opens a
window with a black drawing canvas, a Submit button, a Clear button, and labels
that show the prediction. There is almost NO deep learning in this file — it is
pure user interface. The actual recognition is delegated to inference.py.

Run it with:  `python app.py`   (after `python train.py` has created model.pth)

WHERE THIS FITS IN THE PROJECT
------------------------------
    model.py ─────────┐
    train.py ──> model.pth ──┐
                             v
    app.py  ── user draws ──> inference.py ── returns (digit, confidences)
            <── shows result ──┘

THE ONE TRICKY DESIGN DECISION: THE "PARALLEL PIL IMAGE"
--------------------------------------------------------
A Tkinter Canvas is a drawing surface, but you cannot easily read its pixels
back out as an image — and the model needs pixels. The clean solution: keep a
SECOND, invisible image (a PIL.Image) and draw every single stroke onto BOTH
surfaces at the same time.
  - The Tkinter Canvas is what the USER sees.
  - The parallel PIL.Image is what the MODEL sees.
They stay perfectly identical because `_paint()` always updates both together.

HOW A TKINTER APP WORKS (the event loop)
----------------------------------------
A GUI program does not run top-to-bottom and exit. Instead:
  1. You build the widgets (canvas, buttons, labels).
  2. You "bind" functions to events ("when the mouse is dragged, call _on_drag").
  3. You call root.mainloop(), which sits forever waiting for events (clicks,
     drags, button presses) and calling the matching function each time.
So the flow of this file is event-driven, not linear.

FLOW WHEN THE USER DRAWS AND SUBMITS
------------------------------------
    mouse press      -> _on_press   -> _paint  (start a stroke)
    mouse drag       -> _on_drag    -> _paint  (extend the stroke)
    mouse release    -> _on_release           (end the stroke)
    click "Submit"   -> _on_submit  -> inference.predict(model, pil_image)
                                    -> update the prediction labels
    click "Clear"    -> _on_clear             (wipe both surfaces)
================================================================================
"""

import os
import tkinter as tk  # Python's built-in GUI toolkit — no extra install needed

from PIL import Image, ImageDraw  # used for the invisible "parallel" image

from inference import load_model, predict

# Canvas is 280x280 — exactly 10x the model's 28x28 input, so shrinking later
# is clean and simple. 280px also gives enough room for a comfortable stroke.
CANVAS_SIZE = 280

# Stroke thickness in canvas pixels. After the 10x downscale to 28x28 this
# becomes ~1.8px — thick enough to survive the shrink. A thinner stroke would
# almost vanish at 28x28 and the model would see a faint, broken digit.
STROKE_WIDTH = 18

BG_COLOR = "black"   # MNIST is white-digit-on-black, so we match that
INK_COLOR = "white"

MODEL_PATH = "model.pth"


class DigitRecognizerApp:
    """Builds the window and holds all the event-handler logic.

    Wrapping everything in a class lets each handler share state (the canvas,
    the parallel PIL image, the loaded model) via `self`, instead of juggling
    global variables.
    """

    def __init__(self, root: tk.Tk) -> None:
        # `root` is the top-level window object Tkinter gave us.
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.root.resizable(False, False)  # fixed-size window, simpler layout

        # Load the trained network ONCE, when the app starts. Loading it on
        # every Submit click would be needlessly slow.
        self.model = load_model(MODEL_PATH)

        # ---- THE PARALLEL PIL IMAGE (see the header note) ----
        # "L" = 8-bit grayscale; color=0 = all black, matching the canvas.
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        # ImageDraw gives us pen/brush methods (line, ellipse) for that image.
        self.draw = ImageDraw.Draw(self.image)

        # Remember the previous mouse position so we can connect dots into a
        # smooth line. None means "no stroke in progress".
        self._last_x: int | None = None
        self._last_y: int | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        """Create every widget and arrange it in the window grid."""
        # ---- THE DRAWING CANVAS ----
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg=BG_COLOR,
            highlightthickness=0,  # remove the default focus border
        )
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

        # "Binding" connects a mouse event to one of our methods. Tkinter calls
        # the method automatically and passes an `event` object holding, among
        # other things, the cursor's x/y position.
        self.canvas.bind("<Button-1>", self._on_press)       # left-click down
        self.canvas.bind("<B1-Motion>", self._on_drag)       # drag with button
        self.canvas.bind("<ButtonRelease-1>", self._on_release)  # button up

        # ---- BUTTONS ----
        # `command` is the function to call when the button is clicked.
        tk.Button(self.root, text="Submit", command=self._on_submit).grid(
            row=1, column=0, sticky="ew", padx=10, pady=(0, 10)
        )
        tk.Button(self.root, text="Clear", command=self._on_clear).grid(
            row=1, column=1, sticky="ew", padx=10, pady=(0, 10)
        )

        # ---- BIG PREDICTION LABEL ----
        self.prediction_label = tk.Label(
            self.root, text="Draw a digit", font=("Helvetica", 28, "bold")
        )
        self.prediction_label.grid(row=2, column=0, columnspan=2, pady=(0, 4))

        # ---- PER-DIGIT CONFIDENCE BREAKDOWN ----
        # A monospace ("Courier") font so the little bar chart lines up neatly.
        self.confidence_label = tk.Label(
            self.root,
            text="",
            font=("Courier", 11),
            justify="left",
            anchor="w",
        )
        self.confidence_label.grid(
            row=3, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="w"
        )

    def _on_press(self, event: tk.Event) -> None:
        """Mouse button pressed: begin a new stroke at the click location."""
        self._last_x, self._last_y = event.x, event.y
        # Draw a zero-length segment so a single click still leaves a dot.
        self._paint(event.x, event.y, event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        """Mouse dragged with the button held: extend the current stroke."""
        # Connect the previous position to the current one with a line segment.
        if self._last_x is not None and self._last_y is not None:
            self._paint(self._last_x, self._last_y, event.x, event.y)
        self._last_x, self._last_y = event.x, event.y

    def _on_release(self, _event: tk.Event) -> None:
        """Mouse button released: the current stroke is finished."""
        # Reset so the next press starts a fresh, disconnected stroke.
        self._last_x = self._last_y = None

    def _paint(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Draw one line segment onto BOTH the visible canvas and the PIL image.

        This is the method that keeps the two surfaces identical. We draw a
        line for the segment plus a filled circle at each end ("round caps") so
        that consecutive segments join smoothly without visible gaps.
        """
        radius = STROKE_WIDTH / 2

        # --- 1. Draw on the visible Tkinter canvas (what the user sees) ---
        self.canvas.create_line(
            x0, y0, x1, y1,
            fill=INK_COLOR, width=STROKE_WIDTH, capstyle=tk.ROUND, smooth=True,
        )
        for x, y in ((x0, y0), (x1, y1)):
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                fill=INK_COLOR, outline=INK_COLOR,
            )

        # --- 2. Draw the SAME strokes on the invisible PIL image ---
        # (what the model will see). fill=255 = white on the grayscale image.
        self.draw.line((x0, y0, x1, y1), fill=255, width=STROKE_WIDTH)
        for x, y in ((x0, y0), (x1, y1)):
            self.draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius), fill=255
            )

    def _on_submit(self) -> None:
        """Submit clicked: run the drawing through the model and show results."""
        # Hand the parallel PIL image to inference.py. It returns the winning
        # digit and a list of 10 confidence values.
        digit, confidences = predict(self.model, self.image)

        # Update the big label with the winning digit.
        self.prediction_label.config(text=f"Prediction: {digit}")

        # Build a small text bar-chart: one line per digit, with a percentage
        # and a row of '#' whose length is proportional to the confidence.
        # Showing ALL ten lets the user see the model's second-best guess.
        lines = [
            f"{i}: {conf * 100:5.1f}%  {'#' * round(conf * 20)}"
            for i, conf in enumerate(confidences)
        ]
        self.confidence_label.config(text="\n".join(lines))

    def _on_clear(self) -> None:
        """Clear clicked: wipe both surfaces and reset the labels."""
        self.canvas.delete("all")  # remove every shape from the visible canvas
        # Paint the whole PIL image black again (fill=0).
        self.draw.rectangle((0, 0, CANVAS_SIZE, CANVAS_SIZE), fill=0)
        self.prediction_label.config(text="Draw a digit")
        self.confidence_label.config(text="")


def main() -> None:
    """Entry point: check the model exists, build the window, start the app."""
    # The app is useless without trained weights, so fail early with a clear
    # message rather than crashing deep inside load_model().
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"'{MODEL_PATH}' not found. Run 'python train.py' once first."
        )

    # tk.Tk() creates the main application window.
    root = tk.Tk()
    # Build our app on top of that window. We do not need to keep the returned
    # object in a variable — the window itself holds a reference to it.
    DigitRecognizerApp(root)
    # mainloop() hands control to Tkinter: it waits for events (clicks, drags)
    # and dispatches them to our handlers. It only returns when the window is
    # closed. Nothing after this line runs until then.
    root.mainloop()


if __name__ == "__main__":
    main()
