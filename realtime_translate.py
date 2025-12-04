# realtime_translate.py
import cv2, numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from pathlib import Path
import pyttsx3
import time

MODEL_PATH = "models/model.h5"
LABELS_PATH = "models/labels.npy"
SEQ_LENGTH = 30
IMG_SHAPE = (128,128)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def get_hand_roi(image, hand_landmarks):
    h, w, _ = image.shape
    xs = [lm.x for lm in hand_landmarks.landmark]
    ys = [lm.y for lm in hand_landmarks.landmark]
    x_min = int(max(0, min(xs) * w) - 20)
    x_max = int(min(w, max(xs) * w) + 20)
    y_min = int(max(0, min(ys) * h) - 20)
    y_max = int(min(h, max(ys) * h) + 20)
    if x_max<=x_min or y_max<=y_min:
        return None
    return image[y_min:y_max, x_min:x_max]

def main():
    model = load_model(MODEL_PATH)
    labels = np.load(LABELS_PATH, allow_pickle=True)
    print("Loaded labels:", labels)
    engine = pyttsx3.init()
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)

    buffer = []  # rolling buffer of frames
    prediction_history = []
    last_spoken = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        display_frame = frame.copy()

        if res.multi_hand_landmarks:
            roi = get_hand_roi(frame, res.multi_hand_landmarks[0])
            mp_drawing.draw_landmarks(display_frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            if roi is not None and roi.size != 0:
                roi_resized = cv2.resize(roi, IMG_SHAPE)
                buffer.append(roi_resized / 255.0)
                if len(buffer) > SEQ_LENGTH:
                    buffer.pop(0)
                # show ROI
                x_offset = 10; y_offset = 60
                small = cv2.resize(roi, (160,160))
                display_frame[y_offset:y_offset+160, x_offset:x_offset+160] = small
            else:
                continue

        # if buffer full, predict
        if len(buffer) == SEQ_LENGTH:
            x = np.array([buffer], dtype=np.float32)  # shape (1, T, H, W, C)
            preds = model.predict(x, verbose=0)[0]
            idx = preds.argmax()
            conf = preds[idx]
            label = labels[idx]
            prediction_history.append(label)
            # smoothing simple: most common label in last N preds
            if len(prediction_history) > 10:
                prediction_history.pop(0)
            from collections import Counter
            common_label, freq = Counter(prediction_history).most_common(1)[0]

            cv2.putText(display_frame, f"{common_label} ({conf:.2f})", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            # speak if label stable and not spoken recently
            if freq >= 6 and time.time() - last_spoken > 1.5:
                engine.say(common_label)
                engine.runAndWait()
                last_spoken = time.time()

        cv2.imshow("Real-Time Translator", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
