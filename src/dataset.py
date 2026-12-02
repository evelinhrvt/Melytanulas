"""PyTorch Dataset és DataLoaderek a splits.csv alapján."""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.config import CLASS_TO_IDX, CLASSES, DATA_PROCESSED, IMG_SIZE, MEAN, SPLITS_CSV, STD

SPLITS = ["train", "val", "test_public", "test_own"]


def get_transform(train: bool, augment: bool = True):
    """Augmentáció CSAK a tanítószeten – a val/test képek változatlanok maradnak."""
    if train and augment:
        return T.Compose([
            T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(25, fill=tuple(int(m * 255) for m in MEAN)),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class ComponentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df.path.tolist()
        self.labels = df.label.map(CLASS_TO_IDX).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(DATA_PROCESSED / self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def load_splits():
    return pd.read_csv(SPLITS_CSV)


def make_loaders(batch_size=32, augment=True, num_workers=2, splits=SPLITS):
    df = load_splits()
    loaders = {}
    for s in splits:
        d = df[df.split == s]
        if len(d) == 0:
            continue
        ds = ComponentDataset(d, get_transform(train=(s == "train"), augment=augment))
        loaders[s] = DataLoader(ds, batch_size=batch_size, shuffle=(s == "train"),
                                num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return loaders, df


def class_weights(df: pd.DataFrame):
    """Inverz gyakoriság: a ritka osztály (pl. dióda) hibája többet számít a lossban."""
    counts = df[df.split == "train"].label.value_counts().reindex(CLASSES, fill_value=1)
    w = len(df[df.split == "train"]) / (len(CLASSES) * counts.to_numpy())
    return torch.tensor(w, dtype=torch.float32)
