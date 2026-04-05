"""
client.py
=========
Federated Learning Client
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"[GPU] Could not set memory growth: {e}")

import argparse
import logging
import numpy as np
import pandas as pd
import flwr as fl
from model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

LOCAL_EPOCHS       = 3      
BATCH_SIZE         = 16
IMG_SIZE           = 224    
VALIDATION_SPLIT   = 0.15   
SERVER_ADDRESS     = "127.0.0.1:8080"
DP_NOISE_MULTIPLIER = 0.01

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _load_and_preprocess_image(img_path_tensor: tf.Tensor) -> np.ndarray:
    from PIL import Image
    path_str = img_path_tensor.numpy().decode("utf-8")
    with Image.open(path_str) as img:
        img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img, dtype=np.float32)
    return img_array

def _decode_image(img_path: tf.Tensor, label: tf.Tensor):
    image = tf.py_function(func=_load_and_preprocess_image, inp=[img_path], Tout=tf.float32)
    image.set_shape([IMG_SIZE, IMG_SIZE, 3])
    return image, label

def _build_dataset(img_paths: list[str], labels: list[int], shuffle: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((img_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(img_paths), seed=42)
    return ds.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def load_data(hospital_id: int):
    silo_dir    = os.path.join(BASE_DIR, "client_data", f"hospital_{hospital_id}")
    labels_csv  = os.path.join(silo_dir, "labels.csv")
    images_dir  = os.path.join(silo_dir, "images")

    if not os.path.exists(labels_csv):
        raise FileNotFoundError(f"labels.csv not found. Run data_split.py first.")

    df = pd.read_csv(labels_csv)
    img_paths, valid_labels = [], []

    for _, row in df.iterrows():
        for ext in [".png", ".jpeg", ".jpg"]:
            candidate = os.path.join(images_dir, f"{row['id_code']}{ext}")
            if os.path.exists(candidate):
                img_paths.append(candidate)
                valid_labels.append(int(row["diagnosis"]))
                break

    split_idx  = int(len(img_paths) * (1.0 - VALIDATION_SPLIT))
    train_ds = _build_dataset(img_paths[:split_idx], valid_labels[:split_idx], shuffle=True)
    val_ds   = _build_dataset(img_paths[split_idx:], valid_labels[split_idx:], shuffle=False)

    logger.info("[Hospital %d] Train: %d samples | Val: %d samples", hospital_id, split_idx, len(img_paths) - split_idx)
    return train_ds, val_ds

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, hospital_id: int) -> None:
        super().__init__()
        self.hospital_id = hospital_id
        self.model       = create_model()
        self.train_ds, self.val_ds = load_data(hospital_id)
        
        self.num_train_samples = sum(batch[0].shape[0] for batch in self.train_ds)
        self.num_val_samples   = sum(batch[0].shape[0] for batch in self.val_ds)

    def get_parameters(self, config: dict) -> list[np.ndarray]:
        return self.model.get_weights()

    def fit(self, parameters: list[np.ndarray], config: dict) -> tuple[list[np.ndarray], int, dict]:
        self.model.set_weights(parameters)
        history = self.model.fit(self.train_ds, epochs=LOCAL_EPOCHS, validation_data=self.val_ds, verbose=1)
        
        trained_weights = self.model.get_weights()
        noisy_weights = []
        for w_var, w_val in zip(self.model.weights, trained_weights):
            if w_var.trainable:
                std_w = np.std(w_val)
                noisy_weights.append(w_val + np.random.normal(loc=0.0, scale=DP_NOISE_MULTIPLIER * std_w if std_w > 0 else 1e-5, size=w_val.shape))
            else:
                noisy_weights.append(w_val)

        return noisy_weights, self.num_train_samples, {"train_loss": float(history.history["loss"][-1]), "train_accuracy": float(history.history["accuracy"][-1])}

    def evaluate(self, parameters: list[np.ndarray], config: dict) -> tuple[float, int, dict]:
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.val_ds, verbose=0)
        return float(loss), self.num_val_samples, {"accuracy": float(accuracy)}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated Learning Client")
    parser.add_argument("--hospital_id", type=int, required=True, choices=[1, 2, 3, 4, 5], help="Hospital silo ID (1-5).")
    parser.add_argument("--server_address", type=str, default=SERVER_ADDRESS, help="FL server address")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    logger.info("Starting FL Client — Hospital %d", args.hospital_id)
    fl.client.start_numpy_client(server_address=args.server_address, client=FlowerClient(hospital_id=args.hospital_id))