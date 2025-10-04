# CamMouse (basic hand-to-mouse)

This is a first step toward a camera-based hand tracking mouse controller.

What it does now
- Uses your index fingertip to move the system cursor.
- First run asks you to calibrate a comfortable region in your camera view.
- Press `c` while running to recalibrate.

Planned next steps
- Add gestures for click, right-click, drag, scroll, volume, etc.

Requirements
- Windows (tested), webcam.
- Python 3.9+.

Install
1. Create/activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`

Run
- `python cammouse.py`

Controls
- Calibration steps:
  1. Move your index fingertip to the top-left of the desired "mouse area", press `s`.
  2. Move your index fingertip to the bottom-right, press `s`.
  3. Press `s` again to confirm. `c` to restart, `q`/`ESC` to cancel.
- While running: `c` to recalibrate, `q`/`ESC` to quit.

Troubleshooting
- If the camera opens slowly on Windows, DirectShow is used (`cv2.CAP_DSHOW`).
- If the cursor is jittery, increase the `smoothing` factor in `cammouse.py`.
- If the pointer moves in the opposite direction, ensure the window shows a mirrored (selfie) view. Movement should feel natural.
