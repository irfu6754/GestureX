# GestureX

GestureX is a beginner-friendly starting point for real-time hand tracking on macOS. The program detects one hand, draws its 21 landmarks and connecting lines, and displays one of four rule-based labels: `OPEN_PALM`, `FIST`, `PINCH`, or `UNKNOWN`. Gesture recognition is geometric and does not control the computer.

## Run the hand tracker

From the project root, run:

```bash
.venv/bin/python src/hand_tracking.py
```

On first launch, the program downloads the MediaPipe Hand Landmarker model into `data/hand_landmarker.task`. This needs an internet connection. macOS may ask for permission to use the camera; allow it for the terminal or app running Python. Press **Q** in the webcam window to quit.

If the camera cannot be opened, check that no other app is using it and that camera access is enabled in **System Settings → Privacy & Security → Camera**.
