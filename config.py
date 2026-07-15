
import os

dataset_folder = "DATASET"
training_images_folder = os.path.join(dataset_folder, "train")
testing_images_folder = os.path.join(dataset_folder, "test")

training_data_file = "train_data.npy"
testing_data_file = "test_data.npy"

trained_models_folder = "models"
results_folder = "results"
logs_folder = "logs"

os.makedirs(trained_models_folder, exist_ok=True)
os.makedirs(results_folder, exist_ok=True)
os.makedirs(logs_folder, exist_ok=True)

trained_model_path = os.path.join(trained_models_folder, "model.pkl")
label_encoder_path = os.path.join(trained_models_folder, "label_encoder.pkl")

classification_report_path = os.path.join(results_folder, "classification_report.txt")
confusion_matrix_image_path = os.path.join(results_folder, "confusion_matrix.png")

training_log_file = os.path.join(logs_folder, "training.log")

random_seed = 42

cpu_cores_to_use = -1

webcam_index = 0