import torch
import os

# ======================
# PATH CONFIGURATION
# ======================

BASE_DATA_DIR = "data"

# Auto-detect correct ham folder
if os.path.exists(os.path.join(BASE_DATA_DIR, "ham10000")):
    DATA_DIR = os.path.join(BASE_DATA_DIR, "ham10000")
elif os.path.exists(os.path.join(BASE_DATA_DIR, "ham1000")):
    DATA_DIR = os.path.join(BASE_DATA_DIR, "ham1000")
else:
    raise FileNotFoundError("HAM10000 dataset folder not found inside data/")

METADATA_FILE = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
MODEL_SAVE_PATH = "models/classification/"

# ======================
# IMAGE CONFIG
# ======================

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 7

# ======================
# TRAINING CONFIG
# ======================

EPOCHS = 10
LR = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']