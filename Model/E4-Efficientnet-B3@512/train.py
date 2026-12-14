import os
import json
import time
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models
from torchvision.transforms import v2, InterpolationMode
from tqdm.auto import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)

CFG = {
    "exp_name": "E4_efficientnet_b3_512",
    "arch": "efficientnet_b3",
    "input_size": 512,
    "batch_size": 8,
    "accum_steps": 2,
    "num_classes": 6,
    "lr": 7e-5,
    "weight_decay": 5e-4,
    "label_smoothing": 0.05,
    "dropout": 0.3,
    "epochs": 30,
    "warmup_epochs": 2,
    "t_max": 30,
    "patience": 8,
    "seeds": [42],
}

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR", "Ungradable"]
EXPECTED = {"train": 6835, "valid": 2733, "test": 4105}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_DIR = Path(__file__).resolve().parent
BASE_DIR = MODEL_DIR.parent
DATA_ROOT = BASE_DIR / "Dataset"
CACHE_DIR = DATA_ROOT / "ddr_cache_512"
OUT_DIR = MODEL_DIR / "Output"

NUM_WORKERS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build_eval_transform(input_size):
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((input_size, input_size), interpolation=InterpolationMode.BILINEAR, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def read_split(split):
    rows = []
    txt_file = DATA_ROOT / f"{split}.txt"
    if not txt_file.exists():
        raise FileNotFoundError(f"File not found: {txt_file}")
    for line in txt_file.read_text().splitlines():
        if not line.strip():
            continue
        name, label = line.strip().rsplit(maxsplit=1)
        rows.append((name, int(label)))
    df = pd.DataFrame(rows, columns=["filename", "label"])
    assert len(df) == EXPECTED[split], f"{split}: {len(df)} rows, expected {EXPECTED[split]}"
    assert df.filename.is_unique, f"{split}: duplicate filenames detected"
    assert df.label.between(0, 5).all(), f"{split}: labels out of range 0-5"
    return df


class RandomGeometric:
    def __call__(self, img):
        h, w = img.shape[:2]
        fx = -1.0 if random.random() < 0.5 else 1.0
        fy = -1.0 if random.random() < 0.5 else 1.0
        theta = np.deg2rad(random.uniform(-180, 180))
        scale = random.uniform(0.9, 1.1)
        ratio = random.uniform(0.9, 1.1)
        tx = random.uniform(-0.05, 0.05) * w
        ty = random.uniform(-0.05, 0.05) * h

        flip = np.diag([fx, fy])
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        zoom = np.diag([scale * np.sqrt(ratio), scale / np.sqrt(ratio)])
        A = zoom @ rot @ flip
        center = np.array([(w - 1) / 2, (h - 1) / 2])
        b = center + np.array([tx, ty]) - A @ center
        return cv2.warpAffine(
            img, np.column_stack([A, b]), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )


class DDRDataset(Dataset):
    def __init__(self, df, input_size, train=False):
        self.paths, self.labels, self.train = df.path.tolist(), df.label.tolist(), train
        self.geometric = RandomGeometric()
        self.to_image = v2.ToImage()
        self.jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
        self.final = build_eval_transform(input_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_rgb(self.paths[i])
        if self.train:
            img = self.jitter(self.to_image(self.geometric(img)))
        return self.final(img), self.labels[i]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_model(arch, num_classes):
    drop = CFG["dropout"]
    if arch == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(
            nn.Dropout(p=drop),
            nn.Linear(model.classifier.in_features, num_classes),
        )
    elif arch == "efficientnet_b3":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(
            nn.Dropout(p=drop),
            nn.Linear(model.classifier[1].in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


def build_loaders(dfs, seed):
    size = CFG["input_size"]
    counts = dfs["train"].label.value_counts()
    weights = torch.tensor((1.0 / dfs["train"].label.map(counts)).tolist(), dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights, num_samples=len(weights), replacement=True,
        generator=torch.Generator().manual_seed(seed)
    )
    common = dict(
        batch_size=CFG["batch_size"],
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=1 if NUM_WORKERS > 0 else None,
    )
    train = DataLoader(
        DDRDataset(dfs["train"], size, train=True), sampler=sampler,
        generator=torch.Generator().manual_seed(seed), **common
    )
    valid = DataLoader(DDRDataset(dfs["valid"], size), shuffle=False, **common)
    test = DataLoader(DDRDataset(dfs["test"], size), shuffle=False, **common)
    return train, valid, test


def run_epoch(model, loader, criterion, optimizer=None, scaler=None, accum_steps=1, desc=""):
    training = optimizer is not None
    model.train(training)
    total_loss, total_samples, correct_samples, labels, probs = 0.0, 0, 0, [], []
    if training:
        optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=desc, leave=False)
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(pbar):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP and training):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                scaler.scale(loss / accum_steps).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(y)
            total_samples += len(y)
            correct_samples += (logits.argmax(1) == y).sum().item()
            labels.append(y.cpu())
            probs.append(logits.detach().float().softmax(1).cpu())
            pbar.set_postfix(
                loss=f"{total_loss / total_samples:.4f}",
                acc=f"{correct_samples / total_samples:.4f}",
            )

    labels, probs = torch.cat(labels).numpy(), torch.cat(probs).numpy()
    return total_loss / len(labels), labels, probs


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=range(CFG["num_classes"]), average="macro", zero_division=0)


def compute_metrics(y_true, probs):
    y_pred = probs.argmax(1)
    kw = dict(labels=range(CFG["num_classes"]), average="macro", zero_division=0)
    ordinal = (y_true < 5) & (y_pred < 5)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, **kw),
        "macro_recall": recall_score(y_true, y_pred, **kw),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_auc_ovr": roc_auc_score(
            y_true, probs / probs.sum(1, keepdims=True),
            multi_class="ovr", average="macro", labels=range(CFG["num_classes"])
        ),
        "qwk_grade0_4": cohen_kappa_score(y_true[ordinal], y_pred[ordinal], weights="quadratic"),
        "qwk_coverage": float(ordinal.mean()),
    }


def run_seed(dfs, seed):
    print(f"\n===== {CFG['exp_name']} | seed {seed} =====", flush=True)
    seed_everything(seed)
    train_loader, valid_loader, test_loader = build_loaders(dfs, seed)

    model = build_model(CFG["arch"], CFG["num_classes"]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=CFG["warmup_epochs"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG["t_max"] - CFG["warmup_epochs"], eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[CFG["warmup_epochs"]]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    ckpt = OUT_DIR / f"best_seed{seed}.pt"
    best_f1, best_epoch, wait, history = -1.0, 0, 0, []

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, y_tr, p_tr = run_epoch(
            model, train_loader, criterion, optimizer, scaler, CFG["accum_steps"],
            desc=f"Epoch {epoch:02d}/{CFG['epochs']} [Train]"
        )
        val_loss, y_val, p_val = run_epoch(
            model, valid_loader, criterion,
            desc=f"Epoch {epoch:02d}/{CFG['epochs']} [Valid]"
        )
        scheduler.step()

        train_acc = accuracy_score(y_tr, p_tr.argmax(1))
        train_f1 = macro_f1(y_tr, p_tr.argmax(1))
        val_acc = accuracy_score(y_val, p_val.argmax(1))
        val_f1 = macro_f1(y_val, p_val.argmax(1))

        history.append(dict(
            epoch=epoch,
            lr=lr,
            train_loss=train_loss,
            train_acc=train_acc,
            train_macro_f1=train_f1,
            val_loss=val_loss,
            val_acc=val_acc,
            val_macro_f1=val_f1,
        ))
        pd.DataFrame(history).to_csv(OUT_DIR / f"history_seed{seed}.csv", index=False)

        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            torch.save({
                "model_state": model.state_dict(), "arch": CFG["arch"],
                "input_size": CFG["input_size"], "class_names": CLASS_NAMES,
                "seed": seed, "epoch": epoch, "val_macro_f1": val_f1
            }, ckpt)
        else:
            wait += 1

        print(
            f"Epoch {epoch:02d}/{CFG['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} "
            f"{'*' if improved else ''} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if wait >= CFG["patience"]:
            print("Early stopping triggered.", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True)["model_state"])
    _, y_test, p_test = run_epoch(model, test_loader, criterion, desc="Testing")
    y_pred = p_test.argmax(1)

    pred = dfs["test"][["filename"]].copy()
    pred["y_true"], pred["y_pred"] = y_test, y_pred
    for i in range(CFG["num_classes"]):
        pred[f"prob_{i}"] = p_test[:, i]
    pred.to_csv(OUT_DIR / f"test_predictions_seed{seed}.csv", index=False)

    report = classification_report(
        y_test, y_pred, labels=range(CFG["num_classes"]),
        target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    (OUT_DIR / f"report_seed{seed}.txt").write_text(report)
    print(report)

    result = {
        "seed": seed, "best_epoch": best_epoch, "val_macro_f1": best_f1,
        **{f"test_{k}": v for k, v in compute_metrics(y_test, p_test).items()}
    }
    (OUT_DIR / f"metrics_seed{seed}.json").write_text(json.dumps(result, indent=2))

    del model, optimizer, train_loader, valid_loader, test_loader
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Device   :", torch.cuda.get_device_name(0) if USE_AMP else "CPU (Enable CUDA GPU!)")
    print("PyTorch  :", torch.__version__, "| workers:", NUM_WORKERS)
    print("Data Root:", DATA_ROOT)
    print("Cache Dir:", CACHE_DIR)
    print("Out Dir  :", OUT_DIR)

    dfs = {s: read_split(s) for s in EXPECTED}

    all_imgs = [p for p in DATA_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    print(f"Total images found in Dataset/: {len(all_imgs)}")
    if all_imgs:
        print("Sample 3 paths:", [str(p.relative_to(DATA_ROOT)) for p in all_imgs[:3]])

    by_split_and_stem = {}
    by_stem = {}
    for p in all_imgs:
        by_stem[p.stem] = str(p)
        for part in p.parts:
            if part.lower() in {"train", "valid", "test"}:
                by_split_and_stem[(part.lower(), p.stem)] = str(p)

    for split, df in dfs.items():
        paths, missing = [], []
        for n in df.filename:
            stem = Path(n).stem
            found = by_split_and_stem.get((split, stem)) or by_stem.get(stem)
            if found is None:
                missing.append(n)
            paths.append(found)
        assert not missing, f"Incomplete {split} cache ({len(missing)} missing), e.g.: {missing[:3]}"
        df["path"] = paths

    results = [run_seed(dfs, s) for s in CFG["seeds"]]
    res = pd.DataFrame(results).set_index("seed")
    res.to_csv(OUT_DIR / "results_all_seeds.csv")
    print("\n=== Summary Results ===")
    print(res.T.round(4))

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for seed in res.index:
        h = pd.read_csv(OUT_DIR / f"history_seed{seed}.csv")
        line, = axes[0].plot(h.epoch, h.train_loss, label=f"train {seed}")
        axes[0].plot(h.epoch, h.val_loss, "--", color=line.get_color(), label=f"val {seed}")
        axes[1].plot(h.epoch, h.train_acc, color=line.get_color(), label=f"train {seed}")
        axes[1].plot(h.epoch, h.val_acc, "--", color=line.get_color(), label=f"val {seed}")
        axes[2].plot(h.epoch, h.train_macro_f1, color=line.get_color(), label=f"train {seed}")
        axes[2].plot(h.epoch, h.val_macro_f1, "--", color=line.get_color(), label=f"val {seed}")
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[1].set(title="Accuracy", xlabel="Epoch")
    axes[2].set(title="Macro-F1", xlabel="Epoch")
    for ax in axes:
        ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_curves.png", dpi=200)
    plt.close(fig)

    cms = []
    for seed in res.index:
        p = pd.read_csv(OUT_DIR / f"test_predictions_seed{seed}.csv")
        cms.append(confusion_matrix(p.y_true, p.y_pred, labels=range(6), normalize="true"))
    cm = np.mean(cms, axis=0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(
                j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                color="white" if cm[i, j] > 0.5 else "black"
            )
    ax.set_xticks(range(6), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(6), CLASS_NAMES)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{CFG['exp_name']} - Test Set")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)