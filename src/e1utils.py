import io
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights
from torchvision.models.quantization import mobilenet_v2 as q_mobilenet_v2
from torchvision.models.quantization import resnet18 as q_resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 10


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def get_loaders(root: str, batch_size: int = 64, num_workers: int = 4,
                seed: int = 42, img_size: int = 224):
    train_tf, eval_tf = get_transforms(img_size)
    train_ds = datasets.ImageFolder(os.path.join(root, "train"), train_tf)
    val_ds = datasets.ImageFolder(os.path.join(root, "val"), eval_tf)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True, worker_init_fn=seed_worker,
                              generator=g, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def get_calib_loader(root: str, n_images: int = 512, batch_size: int = 32,
                     seed: int = 42, img_size: int = 224, num_workers: int = 2):
    # Subset tetap dari data train bukan val dengan transform eval
    _, eval_tf = get_transforms(img_size)
    ds = datasets.ImageFolder(os.path.join(root, "train"), eval_tf)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_images, len(ds)), replace=False)
    return DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size,
                      shuffle=False, num_workers=num_workers)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    # Versi quantizable torchvision (masih FP32). MobileNetV2 di sini memakai
    # ReLU, sedangkan paper memakai ReLU6.
    if name == "resnet18":
        w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = q_resnet18(weights=w, quantize=False)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif name == "mobilenet_v2":
        w = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        m = q_mobilenet_v2(weights=w, quantize=False)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    else:
        raise ValueError(f"Model tidak dikenal: {name}")
    return m


@torch.no_grad()
def evaluate(model: nn.Module, loader, device="cpu", return_logits=False,
             max_batches=None):
    model.eval()
    correct, total = 0, 0
    all_logits, all_labels = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        out = model(x).float().cpu()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
        if return_logits:
            all_logits.append(out)
            all_labels.append(y)
    res = {"top1": 100.0 * correct / total, "n": total}
    if return_logits:
        res["logits"] = torch.cat(all_logits)
        res["labels"] = torch.cat(all_labels)
    return res


def state_dict_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
