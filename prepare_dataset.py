
import logging
import os

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from config import (
    training_images_folder,
    testing_images_folder,
    training_data_file,
    testing_data_file,
    label_encoder_path,
    training_log_file,
)
from utils import get_face_landmarks, normalize_landmarks

logging.basicConfig(
    filename=training_log_file,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def process_image_folder(images_folder, output_file, is_training_data=False):
    """
    Goes through every emotion subfolder inside images_folder, extracts
    landmarks from each image, and saves the result to output_file.

    is_training_data=True means this call should also build (and save)
    the label encoder. The testing pass reuses the one saved during
    training, so "happy" maps to the same number in both.
    """

    landmark_features = []
    emotion_labels = []
    images_processed = 0
    images_skipped = 0

    emotion_names = sorted(
        folder_name for folder_name in os.listdir(images_folder)
        if os.path.isdir(os.path.join(images_folder, folder_name))
    )
    print(f"\nEmotions found: {emotion_names}")

    if is_training_data:
        label_encoder = LabelEncoder()
    else:
        label_encoder = joblib.load(label_encoder_path)

    for emotion_name in emotion_names:
        emotion_folder = os.path.join(images_folder, emotion_name)
        image_file_names = [
            file_name for file_name in os.listdir(emotion_folder)
            if file_name.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        print(f"\nProcessing '{emotion_name}' ({len(image_file_names)} images)")

        for image_file_name in tqdm(image_file_names):
            image = cv2.imread(os.path.join(emotion_folder, image_file_name))
            if image is None:
                images_skipped += 1
                continue

            landmarks, _ = get_face_landmarks(image, static_image_mode=True)
            if landmarks is None or len(landmarks) != 1434:
                images_skipped += 1
                continue

            landmarks = normalize_landmarks(landmarks)

            landmark_features.append(landmarks)
            emotion_labels.append(emotion_name)
            images_processed += 1

    if is_training_data:
        encoded_labels = label_encoder.fit_transform(emotion_labels)
        joblib.dump(label_encoder, label_encoder_path)
    else:
        encoded_labels = label_encoder.transform(emotion_labels)

    feature_matrix = np.asarray(landmark_features)
    label_column = np.asarray(encoded_labels).reshape(-1, 1)
    combined_data = np.hstack((feature_matrix, label_column))
    np.save(output_file, combined_data)

    print(f"\nSaved to: {output_file}")
    print(f"Shape: {combined_data.shape} | processed: {images_processed} | skipped: {images_skipped}")
    logging.info(f"{output_file} -> processed={images_processed}, skipped={images_skipped}")


def main():
    print("=" * 60)
    print("Preparing training data")
    print("=" * 60)
    process_image_folder(training_images_folder, training_data_file, is_training_data=True)

    print("\n" + "=" * 60)
    print("Preparing testing data")
    print("=" * 60)
    process_image_folder(testing_images_folder, testing_data_file, is_training_data=False)


if __name__ == "__main__":
    main()