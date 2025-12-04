# capture_data.py
import cv2
import numpy as np
import os
from pathlib import Path
import mediapipe as mp
import time

# CONFIG
DATA_DIR = Path("data/sequences")
LABEL = "later"            # change per run or pass via CLI (we keep simple)
NUM_SEQUENCES = 5         # how many examples per label
SEQUENCE_LENGTH = 30       # frames per sequence
DELAY_BETWEEN = 1.0        # seconds between sequence captures

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)

def get_hand_roi(image, hand_landmarks):
    h, w, _ = image.shape
    xs = [lm.x for lm in hand_landmarks.landmark]
    ys = [lm.y for lm in hand_landmarks.landmark]
    x_min = int(max(0, min(xs) * w) - 20)
    x_max = int(min(w, max(xs) * w) + 20)
    y_min = int(max(0, min(ys) * h) - 20)
    y_max = int(min(h, max(ys) * h) + 20)
    return image[y_min:y_max, x_min:x_max] if y_max>y_min and x_max>x_min else None

def main():
    label = LABEL
    ensure_dir(DATA_DIR)
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)

    seq_count = 0
    print("Press 'q' to quit.")
    while seq_count < NUM_SEQUENCES:
        print(f"\nGet ready for sequence {seq_count+1}/{NUM_SEQUENCES} for label '{label}'")
        for t in range(int(DELAY_BETWEEN*30)):  # small countdown (approx)
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.putText(frame, f"Starting in {int((DELAY_BETWEEN*30 - t)/30)+1}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.imshow("Capture", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release(); cv2.destroyAllWindows(); return

        frames = []
        frames_collected = 0
        while frames_collected < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret: continue
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                # draw landmarks
                mp_drawing.draw_landmarks(image_bgr, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
                roi = get_hand_roi(image_bgr, results.multi_hand_landmarks[0])
                if roi is not None:
                    roi = cv2.resize(roi, (128,128))
                    frames.append(roi)
                    frames_collected += 1
                    cv2.putText(image_bgr, f"Frame {frames_collected}/{SEQUENCE_LENGTH}", (10,30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            else:
                cv2.putText(image_bgr, "Show your hand clearly", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            cv2.imshow("Capture", image_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release(); cv2.destroyAllWindows(); return

        # Save sequence as npy
        label_dir = DATA_DIR / label
        ensure_dir(label_dir)
        seq_id = len(list(label_dir.glob("*.npy"))) + 1
        out_path = label_dir / f"{label}_{seq_id:03d}.npy"
        np.save(out_path, np.array(frames))  # shape: (sequence_length, 128, 128, 3)
        print(f"Saved {out_path}")
        seq_count += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
