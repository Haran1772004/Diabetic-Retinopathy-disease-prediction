"""
data_split.py
=============
Distributes data evenly into 5 hospital silos.
"""

import os
import shutil
import logging
import pandas as pd
from sklearn.model_selection import StratifiedKFold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data", "aptos2019")
TRAIN_CSV        = os.path.join(DATA_DIR, "train.csv")
IMAGES_DIR       = os.path.join(DATA_DIR, "train_images")
CLIENT_DATA_DIR  = os.path.join(BASE_DIR, "client_data")

NUM_HOSPITALS    = 5  
RANDOM_STATE     = 42

def load_dataframe() -> pd.DataFrame:
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"train.csv not found at: {TRAIN_CSV}")
    return pd.read_csv(TRAIN_CSV)

def kfold_stratified_split(df: pd.DataFrame) -> list[pd.DataFrame]:
    skf = StratifiedKFold(n_splits=NUM_HOSPITALS, shuffle=True, random_state=RANDOM_STATE)
    splits = []
    
    for _, chunk_idx in skf.split(df, df["diagnosis"]):
        splits.append(df.iloc[chunk_idx].reset_index(drop=True))

    for i, split_df in enumerate(splits, start=1):
        logger.info("Hospital %d → %d samples | Class dist: %s", i, len(split_df), split_df["diagnosis"].value_counts().to_dict())

    return splits

def copy_images_and_save_labels(hospital_id: int, split_df: pd.DataFrame) -> None:
    out_dir        = os.path.join(CLIENT_DATA_DIR, f"hospital_{hospital_id}")
    images_out_dir = os.path.join(out_dir, "images")
    labels_path    = os.path.join(out_dir, "labels.csv")

    os.makedirs(images_out_dir, exist_ok=True)
    copied = 0

    for _, row in split_df.iterrows():
        id_code = row["id_code"]
        for ext in [".png", ".jpeg", ".jpg"]:
            src_path = os.path.join(IMAGES_DIR, f"{id_code}{ext}")
            if os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(images_out_dir, f"{id_code}{ext}"))
                copied += 1
                break
                
    split_df[["id_code", "diagnosis"]].to_csv(labels_path, index=False)
    logger.info("[Hospital %d] Images copied: %d. Labels saved.", hospital_id, copied)

def main() -> None:
    logger.info("Starting N-Way Stratified Data Split for %d Hospitals", NUM_HOSPITALS)
    df = load_dataframe()
    splits = kfold_stratified_split(df)
    
    for hospital_id, split_df in enumerate(splits, start=1):
        copy_images_and_save_labels(hospital_id, split_df)

    logger.info("Data split complete!")

if __name__ == "__main__":
    main()