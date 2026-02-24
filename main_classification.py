import os
import torch
from torch.utils.data import DataLoader
from src.classification.dataset import HAMDataset, get_splits
from src.classification.augmentation import get_transforms
from src.classification.model import get_model
from src.classification.train import train_model
from src.classification.evaluate import full_evaluation
from src.config import *

def run(model_name):

    print(f"\n=========== Running {model_name.upper()} ===========\n")

    train_df, val_df, test_df = get_splits()

    train_dataset = HAMDataset(train_df, transform=get_transforms(train=True))
    val_dataset = HAMDataset(val_df, transform=get_transforms(train=False))
    test_dataset = HAMDataset(test_df, transform=get_transforms(train=False))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    model = get_model(model_name)

    model = train_model(model, train_loader, val_loader, model_name)

    model_path = os.path.join(MODEL_SAVE_PATH, model_name + "_best.pth")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    full_evaluation(model, test_loader, model_name)


if __name__ == "__main__":
    run("mobilenet")
    run("resnet")
    run("efficientnet")