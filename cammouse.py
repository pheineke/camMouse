import cv2
import json
import os
import time
from typing import Optional, Tuple

import mediapipe as mp
import numpy as np
import pyautogui

# Global constants
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "cammouse_config.json")
WINDOW_NAME = "CamMouse"

# Configure pyautogui for speed and safety
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False  # Press 'q' or 'ESC' in the app window to quit

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def load_config() -> Optional[dict]:
    if not os.path.exists(CONFIG_PATH):
        return None
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def draw_text(img, text, org, color=(255, 255, 255), scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def get_index_tip_norm(results) -> Optional[Tuple[float, float]]:
    if not results.multi_hand_landmarks:
        return None
    # Use the first detected hand
    hand_landmarks = results.multi_hand_landmarks[0]
    tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    return float(tip.x), float(tip.y)


def calibrate_roi(cap, hands) -> Optional[Tuple[float, float, float, float]]:
    """
    Interactive calibration using your index fingertip as a pointer.
    Step 1: Move fingertip to TOP-LEFT of desired mouse area and press 's'.
    Step 2: Move fingertip to BOTTOM-RIGHT of desired mouse area and press 's'.
    Press 'q' or 'ESC' to cancel.

    Returns normalized ROI (x1, y1, x2, y2) if successful, else None.
    """
    stage = 0
    p1 = None
    p2 = None

    info_color = (0, 255, 255)
    last_feedback = ""
    last_feedback_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Flip for selfie-view for natural control
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Draw hand landmarks for feedback
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        tip = get_index_tip_norm(results)
        if tip:
            tx, ty = tip
            cx, cy = int(tx * w), int(ty * h)
            cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)

        # Instructions
        if stage == 0:
            draw_text(frame, "Calibration: Move fingertip to TOP-LEFT and press 's'", (20, 30), info_color)
        elif stage == 1:
            draw_text(frame, "Calibration: Move fingertip to BOTTOM-RIGHT and press 's'", (20, 30), info_color)
        else:
            draw_text(frame, "Calibration: Done. Press 's' to confirm or 'c' to restart.", (20, 30), info_color)

        # Visualize picked points
        if p1 is not None:
            x1, y1 = int(p1[0] * w), int(p1[1] * h)
            cv2.circle(frame, (x1, y1), 10, (0, 255, 255), -1)
        if p2 is not None:
            x2, y2 = int(p2[0] * w), int(p2[1] * h)
            cv2.circle(frame, (x2, y2), 10, (0, 165, 255), -1)
        if p1 is not None and p2 is not None:
            x1, y1 = int(min(p1[0], p2[0]) * w), int(min(p1[1], p2[1]) * h)
            x2, y2 = int(max(p1[0], p2[0]) * w), int(max(p1[1], p2[1]) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        # Ephemeral feedback
        if time.time() - last_feedback_time < 1.25 and last_feedback:
            draw_text(frame, last_feedback, (20, h - 20), (0, 255, 0))

        draw_text(frame, "Hotkeys: s=select/confirm  c=restart  q/ESC=cancel", (20, h - 50))
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            return None
        if key == ord('c'):
            stage = 0
            p1, p2 = None, None
            last_feedback = "Restarted calibration"
            last_feedback_time = time.time()
        if key == ord('s'):
            if stage in (0, 1):
                if tip is None:
                    last_feedback = "No fingertip detected"
                    last_feedback_time = time.time()
                    continue
                if stage == 0:
                    p1 = tip
                    stage = 1
                    last_feedback = "Top-left set"
                    last_feedback_time = time.time()
                elif stage == 1:
                    p2 = tip
                    stage = 2
                    last_feedback = "Bottom-right set"
                    last_feedback_time = time.time()
            elif stage == 2:
                # Confirm
                if p1 is None or p2 is None:
                    continue
                x1, y1 = p1
                x2, y2 = p2
                # Normalize to ensure x1<x2, y1<y2 and clamp to [0,1]
                rx1, rx2 = sorted([max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))])
                ry1, ry2 = sorted([max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))])
                if abs(rx2 - rx1) < 1e-3 or abs(ry2 - ry1) < 1e-3:
                    last_feedback = "Area too small, restart (press 'c')"
                    last_feedback_time = time.time()
                    continue
                return rx1, ry1, rx2, ry2

    return None


def main():
    print("CamMouse: Hand tracking mouse control")
    print("- First run will ask you to calibrate a comfortable hand area.")
    print("- Press 'c' anytime to recalibrate, 'q' or 'ESC' to quit.")

    # Initialize camera (Windows: use CAP_DSHOW to avoid long delays)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    # Try to set a reasonable resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    screen_w, screen_h = pyautogui.size()

    cfg = load_config()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        if not cfg or "roi" not in cfg:
            print("Starting calibration...")
            roi = calibrate_roi(cap, hands)
            if not roi:
                print("Calibration canceled. Exiting.")
                cap.release()
                cv2.destroyAllWindows()
                return
            cfg = {"roi": roi}
            save_config(cfg)
            print("Calibration saved.")

        rx1, ry1, rx2, ry2 = cfg["roi"]

        # Smoothing filter for mouse movements
        smoothing = 0.3  # 0..1, higher -> follow target more quickly
        prev_x = None
        prev_y = None

        prev_time = time.time()
        fps = 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            # Draw ROI rectangle
            x1, y1 = int(rx1 * w), int(ry1 * h)
            x2, y2 = int(rx2 * w), int(ry2 * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

            tip = get_index_tip_norm(results)
            if tip:
                tx, ty = tip
                # Visual marker
                cv2.circle(frame, (int(tx * w), int(ty * h)), 8, (0, 255, 0), -1)
                # Map to screen coordinates using calibrated ROI
                u = (tx - rx1) / max(1e-6, (rx2 - rx1))
                v = (ty - ry1) / max(1e-6, (ry2 - ry1))
                # Clamp to [0,1]
                u = max(0.0, min(1.0, u))
                v = max(0.0, min(1.0, v))
                target_x = int(u * (screen_w - 1))
                target_y = int(v * (screen_h - 1))

                if prev_x is None:
                    prev_x, prev_y = target_x, target_y

                # Exponential smoothing
                sm_x = int(prev_x * (1 - smoothing) + target_x * smoothing)
                sm_y = int(prev_y * (1 - smoothing) + target_y * smoothing)
                prev_x, prev_y = sm_x, sm_y

                try:
                    pyautogui.moveTo(sm_x, sm_y)
                except Exception:
                    # Ignore sporadic backend errors
                    pass
            else:
                draw_text(frame, "No hand detected", (20, 30), (0, 0, 255))

            # FPS estimate
            now = time.time()
            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_time = now
            draw_text(frame, f"FPS: {fps:.1f}", (20, 60))

            draw_text(frame, "Hotkeys: c=calibrate  q/ESC=quit", (20, h - 20))

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            if key == ord('c'):
                print("Recalibrating...")
                roi = calibrate_roi(cap, hands)
                if roi:
                    rx1, ry1, rx2, ry2 = roi
                    cfg["roi"] = [rx1, ry1, rx2, ry2]
                    save_config(cfg)
                    print("Calibration updated.")
                else:
                    print("Calibration canceled; keeping previous settings.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
