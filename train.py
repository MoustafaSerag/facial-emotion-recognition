
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from config import (
    training_data_file,
    testing_data_file,
    trained_model_path,
    label_encoder_path,
    classification_report_path,
    confusion_matrix_image_path,
    random_seed,
    cpu_cores_to_use,
)


def load_training_and_testing_data():
    training_data = np.load(training_data_file)
    testing_data = np.load(testing_data_file)

    train_features = training_data[:, :-1]
    train_labels = training_data[:, -1].astype(int)

    test_features = testing_data[:, :-1]
    test_labels = testing_data[:, -1].astype(int)

    print(f"Training set: {train_features.shape} | Testing set: {test_features.shape}")
    return train_features, test_features, train_labels, test_labels


def main():
    train_features, test_features, train_labels, test_labels = load_training_and_testing_data()

    label_encoder = joblib.load(label_encoder_path)
    emotion_names = list(label_encoder.classes_)

    print("\nTraining the model...")
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=cpu_cores_to_use,
    )
    model.fit(train_features, train_labels)

    predicted_labels = model.predict(test_features)
    accuracy = accuracy_score(test_labels, predicted_labels)
    report_text = classification_report(test_labels, predicted_labels, target_names=emotion_names)
    matrix = confusion_matrix(test_labels, predicted_labels)

    print(f"\nAccuracy: {accuracy:.4f}\n")
    print(report_text)

    joblib.dump(model, trained_model_path)
    print(f"Model saved to: {trained_model_path}")

    with open(classification_report_path, "w", encoding="utf-8") as report_file:
        report_file.write(report_text)
    print(f"Report saved to: {classification_report_path}")

    matrix_display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=emotion_names)
    figure, axis = plt.subplots(figsize=(6, 6))
    matrix_display.plot(cmap="Blues", ax=axis, colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(confusion_matrix_image_path, dpi=200)
    plt.close()
    print(f"Confusion matrix saved to: {confusion_matrix_image_path}")


if __name__ == "__main__":
    main()