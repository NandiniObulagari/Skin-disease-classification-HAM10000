import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from src.config import *

class HAMDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def get_image_path(self, img_id):
        part1 = os.path.join(DATA_DIR, "HAM10000_images_part_1", img_id + ".jpg")
        part2 = os.path.join(DATA_DIR, "HAM10000_images_part_2", img_id + ".jpg")

        if os.path.exists(part1):
            return part1
        if os.path.exists(part2):
            return part2
        return None

    def __getitem__(self, idx):
        img_id = self.df.loc[idx, 'image_id']
        label = self.df.loc[idx, 'dx']

        img_path = self.get_image_path(img_id)

        if img_path is None:
            raise ValueError(f"Missing image: {img_id}")

        image = Image.open(img_path).convert("RGB")
        label_idx = CLASS_NAMES.index(label)

        if self.transform:
            image = self.transform(image)

        return image, label_idx


def filter_existing_images(df):
    print("Checking dataset integrity...")

    valid_rows = []

    for _, row in df.iterrows():
        img_id = row['image_id']
        part1 = os.path.join(DATA_DIR, "HAM10000_images_part_1", img_id + ".jpg")
        part2 = os.path.join(DATA_DIR, "HAM10000_images_part_2", img_id + ".jpg")

        if os.path.exists(part1) or os.path.exists(part2):
            valid_rows.append(row)

    filtered_df = pd.DataFrame(valid_rows)

    print(f"Original images: {len(df)}")
    print(f"Available images: {len(filtered_df)}")
    print(f"Missing images removed: {len(df) - len(filtered_df)}")

    return filtered_df


def get_splits():
    df = pd.read_csv(METADATA_FILE)

    # 🔥 REMOVE MISSING IMAGES
    df = filter_existing_images(df)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df['dx'],
        random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df['dx'],
        random_state=42
    )

    return train_df, val_df, test_df