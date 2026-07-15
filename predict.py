
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from config import webcam_index, trained_model_path, label_encoder_path
from utils import (
    get_face_landmarks,
    draw_text,
    normalize_landmarks,
    draw_corner_box,
    draw_glow_box,
    draw_glass_panel,
    draw_confidence_bar,
    draw_emotion_timeline,
)

emotion_colors = {
    "happy": (0, 255, 0),
    "sad": (255, 80, 80),
    "neutral": (0, 255, 255),
    "surprise": (0, 165, 255),
}

emotion_display_labels = {
    "happy": "HAPPY",
    "sad": "SAD",
    "neutral": "NEUTRAL",
    "surprise": "SURPRISE",
}

recent_emotions = deque(maxlen=40)

print("Loading model...")
model = joblib.load(trained_model_path)
label_encoder = joblib.load(label_encoder_path)
print("Done.")

webcam = cv2.VideoCapture(webcam_index)
if not webcam.isOpened():
    raise RuntimeError("Cannot open webcam.")

recent_fps_values = deque(maxlen=10)
recent_predictions = deque(maxlen=5)


def get_smoothed_fps(frame_start_time):
    current_fps = 1 / (time.time() - frame_start_time)
    recent_fps_values.append(current_fps)
    return np.mean(recent_fps_values)


def smooth_prediction(predicted_emotion):
    recent_predictions.append(predicted_emotion)
    most_common_emotion, _ = Counter(recent_predictions).most_common(1)[0]
    return most_common_emotion


def get_confidence_percent(feature_row):
    if hasattr(model, "predict_proba"):
        class_probabilities = model.predict_proba(feature_row)
        return float(np.max(class_probabilities) * 100)

    if hasattr(model, "decision_function"):
        decision_score = np.max(model.decision_function(feature_row))
        return float(100 / (1 + np.exp(-decision_score)))

    return 100.0


while True:
    frame_start_time = time.time()
    frame_was_read, video_frame = webcam.read()
    if not frame_was_read:
        break

    video_frame = cv2.flip(video_frame, 1)

    landmarks, bounding_box = get_face_landmarks(video_frame, draw=False, static_image_mode=False)

    if landmarks is not None:
        landmarks = normalize_landmarks(landmarks)
        feature_row = np.asarray(landmarks, dtype=np.float32).reshape(1, -1)

        predicted_label_number = model.predict(feature_row)[0]
        predicted_emotion = label_encoder.inverse_transform([int(predicted_label_number)])[0]
        predicted_emotion = smooth_prediction(predicted_emotion)
        confidence_percent = get_confidence_percent(feature_row)

        box_left, box_top, box_right, box_bottom = bounding_box
        emotion_color = emotion_colors.get(predicted_emotion, (255, 255, 255))

        recent_emotions.append(predicted_emotion)

        draw_glow_box(video_frame, bounding_box, emotion_color, thickness=1, layer_count=4)
        draw_corner_box(video_frame, bounding_box, emotion_color, corner_length=28, thickness=3)

        panel_width, panel_height = 210, 70
        panel_x = box_left
        panel_y = max(box_top - panel_height - 12, 10)
        draw_glass_panel(video_frame, (panel_x, panel_y), (panel_width, panel_height), opacity=0.55)

        label_text = emotion_display_labels.get(predicted_emotion, predicted_emotion.upper())
        draw_text(video_frame, label_text, (panel_x + 14, panel_y + 28), emotion_color, 0.75, 2)

        draw_confidence_bar(
            video_frame,
            (panel_x + 14, panel_y + 42),
            panel_width - 28,
            14,
            confidence_percent,
            emotion_color,
        )
        draw_text(
            video_frame,
            f"{confidence_percent:.0f}%",
            (panel_x + panel_width - 46, panel_y + 54),
            (255, 255, 255),
            0.45,
            1,
        )

    else:
        draw_glass_panel(video_frame, (14, 14), (260, 46), opacity=0.55)
        cv2.putText(
            video_frame,
            "No Face Detected",
            (28, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    current_fps = get_smoothed_fps(frame_start_time)
    frame_height, frame_width = video_frame.shape[:2]

    draw_glass_panel(video_frame, (14, frame_height - 60), (frame_width - 28, 46), opacity=0.5)
    cv2.putText(
        video_frame,
        f"FPS {current_fps:.0f}",
        (28, frame_height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    if recent_emotions:
        draw_emotion_timeline(video_frame, recent_emotions, emotion_colors, (150, frame_height - 32))

    cv2.imshow("Emotion Detection", video_frame)

    key_pressed = cv2.waitKey(1) & 0xFF
    if key_pressed == ord("q"):
        break

webcam.release()
cv2.destroyAllWindows()