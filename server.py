"""
server.py
=========
Federated Learning — Diabetic Retinopathy Diagnosis
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[GPU] Memory growth enabled on {len(gpus)} GPU(s).")
    except RuntimeError as e:
        print(f"[GPU] Could not set memory growth: {e}")
else:
    print("[GPU] No GPU detected — running on CPU.")

import logging
from typing import Optional, Union
import numpy as np
import flwr as fl
from flwr.common import FitRes, Parameters, Scalar, parameters_to_ndarrays, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy
from model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# ── 5-Hospital Configuration ──
NUM_ROUNDS       = 5    
MIN_CLIENTS      = 5    
SERVER_ADDRESS   = "0.0.0.0:8080"

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
GLOBAL_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "global_model.h5")

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def __init__(self, num_rounds: int, **kwargs):
        super().__init__(**kwargs)
        self._total_rounds = num_rounds

    def aggregate_fit(self, server_round: int, results: list[tuple[ClientProxy, FitRes]], failures: list[Union[tuple[ClientProxy, FitRes], BaseException]]) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        logger.info("Round %d/%d — %d clients aggregated | Failures: %d", server_round, self._total_rounds, len(results), len(failures))

        if aggregated_parameters is not None and server_round == self._total_rounds:
            logger.info("Final round complete. Saving global model to: %s", GLOBAL_MODEL_PATH)
            aggregated_ndarrays = parameters_to_ndarrays(aggregated_parameters)
            global_model = create_model()
            global_model.set_weights(aggregated_ndarrays)
            global_model.save(GLOBAL_MODEL_PATH)
            logger.info("Global model saved successfully.")

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss_aggregated, metrics_aggregated = super().aggregate_evaluate(server_round, results, failures)
        if loss_aggregated is not None:
            logger.info("Round %d — Federated Eval | Aggregated Loss: %.4f", server_round, loss_aggregated)
        return loss_aggregated, metrics_aggregated

def get_initial_parameters() -> Parameters:
    logger.info("Initialising global model weights from create_model()...")
    model      = create_model()
    ndarrays   = model.get_weights()
    parameters = ndarrays_to_parameters(ndarrays)
    return parameters

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Federated Learning Server — 5 Hospitals")
    logger.info("=" * 60)

    strategy = SaveModelStrategy(
        num_rounds=NUM_ROUNDS,
        min_available_clients=MIN_CLIENTS,
        min_fit_clients=MIN_CLIENTS,
        min_evaluate_clients=MIN_CLIENTS,
        initial_parameters=get_initial_parameters(),
    )

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )