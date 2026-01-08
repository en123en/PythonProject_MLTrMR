import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation([90, 270]),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

class DFIDDataset(Dataset):
    def __init__(self, root, split='train', transform=None):
        self.root = root
        self.split = split
        self.transform = transform
        list_file = os.path.join(root, f"{split}.txt")
        with open(list_file, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]
        self.samples = [l.split() for l in lines]

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(os.path.join(self.root, path)).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, int(label)

def build_dfid_loader(cfg, mode='train'):
    transform = train_transform if mode == 'train' else val_transform
    dataset = DFIDDataset(cfg.root, mode, transform)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=(mode == 'train'),
                      num_workers=getattr(cfg, 'num_workers', 4), pin_memory=True, drop_last=(mode == 'train'))