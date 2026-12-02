# Copyright (c) 2026 JAMS Authors.
"""Model wrappers, MUT loading, deterministic fine-tuning, and source prediction cache."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import timm
import torch
import torch.nn.functional as nn_func
from timm.data import resolve_model_data_config
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision import transforms as tv_transforms

from jams.data import NUM_CLASSES, load_cifar10_train_dataset
from jams.seeding import make_rng, seed_everything, seed_worker
from jams.transforms import DEFAULT_INITIAL_CAPS, TRANSFORM_NAMES, apply_transform

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from jams.data import ImagePool

LOGGER = logging.getLogger(__name__)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_IMAGE_SIZE = 224
CORRUPTION_PROB = 0.5

HUB_REPO = "chenyaofo/pytorch-cifar-models"
HUB_MODEL_MAP: dict[str, str] = {
    "resnet20": "cifar10_resnet20",
    "resnet56": "cifar10_resnet56",
    "vgg16_bn": "cifar10_vgg16_bn",
    "mobilenetv2": "cifar10_mobilenetv2_x1_0",
}

TIMM_MODEL_MAP: dict[str, str] = {
    "vit_s16": "vit_small_patch16_224",
    "vit_l16": "vit_large_patch16_224",
    "densenet121": "densenet121",
    "convnext_tiny": "convnext_tiny",
    "efficientnet_b0": "efficientnet_b0",
}

ALL_MUT_NAMES: tuple[str, ...] = (
    "resnet20",
    "resnet56",
    "vgg16_bn",
    "mobilenetv2",
    "vit_s16",
    "vit_l16",
)
VALIDITY_MODEL_NAMES: tuple[str, ...] = (
    "densenet121",
    "convnext_tiny",
    "efficientnet_b0",
)


@dataclass(frozen=True)
class PreprocessSpec:
    """Model-specific spatial resize and channel normalization specification."""

    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str = "bicubic"


@dataclass(frozen=True)
class OptimSpec:
    """Optimizer and batching parameters for fine-tuning."""

    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_accum_steps: int = 1
    num_workers: int = 2


@dataclass(frozen=True)
class FinetuneConfig:
    """Hyperparameters for deterministic fine-tuning on CIFAR-10 train."""

    model_name: str
    optim: OptimSpec
    seed: int = 42
    corruption_robust: bool = False


@dataclass(frozen=True)
class SourceCache:
    """Precomputed black-box MUT outputs on all source images in a pool."""

    probs: np.ndarray
    preds: np.ndarray
    u_gini: np.ndarray
    u_margin: np.ndarray


class ClassifierWrapper:
    """Black-box wrapper applying model-specific preprocessing and softmax inference."""

    def __init__(
        self,
        name: str,
        model: nn.Module,
        device: torch.device,
        preprocess: PreprocessSpec,
    ) -> None:
        """Initialize the classifier wrapper.

        Args:
            name: Logical model name.
            model: Underlying PyTorch module.
            device: Target inference device.
            preprocess: Spatial resize and normalization specification.

        """
        self.name = name
        self.device = device
        self.preprocess = preprocess
        self.model = model.to(device).eval()
        self._mean = torch.tensor(preprocess.mean, dtype=torch.float32, device=device).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor(preprocess.std, dtype=torch.float32, device=device).view(
            1, 3, 1, 1
        )

    def _preprocess(self, batch: torch.Tensor) -> torch.Tensor:
        """Move canonical ``[0, 1]`` float32 batch to device, resize, and normalize."""
        tensor = batch.to(device=self.device, dtype=torch.float32)
        if self.preprocess.input_size != tensor.shape[-1]:
            tensor = nn_func.interpolate(
                tensor,
                size=(self.preprocess.input_size, self.preprocess.input_size),
                mode=self.preprocess.interpolation,
                align_corners=False,
            )
        return (tensor - self._mean) / self._std

    def predict_probs_batch(self, batch: torch.Tensor) -> np.ndarray:
        """Run a single float32 forward pass and return softmax probabilities.

        Args:
            batch: Canonical float32 tensor of shape ``(B, 3, 32, 32)`` in ``[0, 1]``.

        Returns:
            Float32 numpy array of shape ``(B, 10)``.

        """
        with torch.no_grad():
            inputs = self._preprocess(batch)
            logits = self.model(inputs)
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy().astype(np.float32)

    def predict_probs(self, images: torch.Tensor, batch_size: int = 50) -> np.ndarray:
        """Predict softmax probabilities across an entire tensor in fixed batches.

        Args:
            images: Canonical float32 tensor of shape ``(N, 3, 32, 32)``.
            batch_size: Number of images per forward pass.

        Returns:
            Float32 numpy array of shape ``(N, 10)``.

        """
        num_images = int(images.shape[0])
        chunks = [
            self.predict_probs_batch(images[start : start + batch_size])
            for start in range(0, num_images, batch_size)
        ]
        return np.concatenate(chunks, axis=0)


def _resolve_timm_norm(
    model: nn.Module,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Resolve channel mean/std from a ``timm`` model config."""
    cfg = resolve_model_data_config(model)
    mean_raw = cfg.get("mean", IMAGENET_MEAN)
    std_raw = cfg.get("std", IMAGENET_STD)
    mean = (float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2]))
    std = (float(std_raw[0]), float(std_raw[1]), float(std_raw[2]))
    return mean, std


def load_mut(
    model_name: str,
    device: torch.device,
    checkpoints_dir: Path | None = None,
) -> ClassifierWrapper:
    """Load one of the 6 MUTs or 3 validity classifiers into a ``ClassifierWrapper``.

    Args:
        model_name: Model identifier from ``ALL_MUT_NAMES`` or ``VALIDITY_MODEL_NAMES``.
        device: Torch device.
        checkpoints_dir: Directory containing fine-tuned ``.pt`` checkpoints for
            ``timm`` models.

    Returns:
        Ready-to-evaluate ``ClassifierWrapper``.

    Raises:
        ValueError: If ``model_name`` is unknown.
        FileNotFoundError: If a required fine-tuned checkpoint is missing.

    """
    if model_name in HUB_MODEL_MAP:
        hub_entry = HUB_MODEL_MAP[model_name]
        model = torch.hub.load(HUB_REPO, hub_entry, pretrained=True, verbose=False, trust_repo=True)
        spec = PreprocessSpec(
            input_size=32, mean=CIFAR_MEAN, std=CIFAR_STD, interpolation="bilinear"
        )
        return ClassifierWrapper(name=model_name, model=model, device=device, preprocess=spec)

    if model_name in TIMM_MODEL_MAP:
        if checkpoints_dir is None:
            msg = f"checkpoints_dir is required to load fine-tuned model {model_name!r}."
            raise FileNotFoundError(msg)
        ckpt_path = checkpoints_dir / f"{model_name}.pt"
        if not ckpt_path.exists():
            msg = f"Missing checkpoint for {model_name!r}: {ckpt_path}"
            raise FileNotFoundError(msg)
        timm_name = TIMM_MODEL_MAP[model_name]
        model = timm.create_model(timm_name, pretrained=False, num_classes=NUM_CLASSES)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        mean, std = _resolve_timm_norm(model)
        interp = "bicubic" if model_name.startswith("vit_") else "bilinear"
        spec = PreprocessSpec(input_size=VIT_IMAGE_SIZE, mean=mean, std=std, interpolation=interp)
        return ClassifierWrapper(name=model_name, model=model, device=device, preprocess=spec)

    msg = f"Unknown model name: {model_name!r}"
    raise ValueError(msg)


class _CifarFinetuneDataset(Dataset[tuple[torch.Tensor, int]]):
    """CIFAR-10 training dataset with optional corruption-robust augmentation."""

    def __init__(
        self,
        base_dataset: datasets.CIFAR10,
        preprocess: PreprocessSpec,
        *,
        corruption_robust: bool,
        seed: int,
    ) -> None:
        self._base = base_dataset
        self._corruption_robust = corruption_robust
        self._seed = seed
        self._epoch = 0
        self._standard_aug = tv_transforms.Compose(
            [
                tv_transforms.RandomCrop(32, padding=4),
                tv_transforms.RandomHorizontalFlip(p=0.5),
                tv_transforms.ToTensor(),
            ]
        )
        self._mean = torch.tensor(preprocess.mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(preprocess.std, dtype=torch.float32).view(3, 1, 1)

    def set_epoch(self, epoch: int) -> None:
        """Update the epoch counter used for deterministic per-sample corruption RNG."""
        self._epoch = epoch

    def __len__(self) -> int:
        """Return total training set size."""
        return len(self._base)

    def _augment_image(self, pil_img: Image.Image, idx: int) -> torch.Tensor:
        """Apply standard or corruption-robust augmentation."""
        if not self._corruption_robust:
            return self._standard_aug(pil_img)
        rng = make_rng(self._seed * 1_000_000 + self._epoch * 100_000 + idx)
        if float(rng.random()) < CORRUPTION_PROB:
            return self._standard_aug(pil_img)
        img_t = tv_transforms.functional.to_tensor(pil_img)
        num_corruptions = int(rng.integers(1, 3))
        chosen = rng.choice(len(TRANSFORM_NAMES), size=num_corruptions, replace=False)
        for tau_i in chosen:
            tau = TRANSFORM_NAMES[int(tau_i)]
            img_t, _ = apply_transform(
                image=img_t,
                tau=tau,
                s_bar=float(rng.uniform(0.0, 1.0)),
                s_max=DEFAULT_INITIAL_CAPS[tau],
                transform_seed=int(rng.integers(0, 2**31 - 1)),
            )
        return img_t

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Return a preprocessed ``(3, 224, 224)`` image tensor and class label."""
        pil_img: Image.Image
        label: int
        pil_img, label = self._base[idx]
        img_t = self._augment_image(pil_img, idx)
        resized = nn_func.interpolate(
            img_t.unsqueeze(0),
            size=(VIT_IMAGE_SIZE, VIT_IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return (resized - self._mean) / self._std, int(label)


def evaluate_clean_accuracy(
    wrapper: ClassifierWrapper,
    pool: ImagePool,
    batch_size: int = 64,
) -> float:
    """Compute clean top-1 classification accuracy on an ``ImagePool``.

    Args:
        wrapper: Classifier wrapper to evaluate.
        pool: Validation or evaluation image pool.
        batch_size: Inference batch size.

    Returns:
        Accuracy in ``[0.0, 1.0]``.

    """
    probs = wrapper.predict_probs(pool.images, batch_size=batch_size)
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == pool.labels))


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    run_cfg: tuple[int, torch.device],
) -> None:
    """Run a single deterministic training epoch with optional bfloat16 autocast."""
    grad_accum, device = run_cfg
    criterion = nn.CrossEntropyLoss()
    use_bf16 = device.type == "cuda"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step_idx, (batch_x, batch_y) in enumerate(loader, start=1):
        inputs = batch_x.to(device, non_blocking=True)
        targets = batch_y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = criterion(model(inputs), targets) / float(grad_accum)
        loss.backward()
        if step_idx % grad_accum == 0 or step_idx == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()


def _train_epochs(
    model: nn.Module,
    train_ds: _CifarFinetuneDataset,
    loader: DataLoader[tuple[torch.Tensor, int]],
    config: FinetuneConfig,
    device: torch.device,
) -> None:
    """Run deterministic AdamW + cosine LR training epochs."""
    optim_cfg = config.optim
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=optim_cfg.lr, weight_decay=optim_cfg.weight_decay
    )
    total_steps = max(1, (len(loader) * optim_cfg.epochs) // optim_cfg.grad_accum_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )
    for epoch in range(optim_cfg.epochs):
        train_ds.set_epoch(epoch)
        _train_one_epoch(model, loader, optimizer, scheduler, (optim_cfg.grad_accum_steps, device))
        LOGGER.info("Finished epoch %d/%d for %s", epoch + 1, optim_cfg.epochs, config.model_name)


def _save_finetuned_checkpoint(
    model: nn.Module,
    config: FinetuneConfig,
    timm_name: str,
    val_acc: float,
    output_path: Path,
) -> None:
    """Persist fine-tuned model weights and metadata to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": config.model_name,
        "timm_name": timm_name,
        "val_clean_acc": val_acc,
        "seed": config.seed,
        "epochs": config.optim.epochs,
        "lr": config.optim.lr,
        "batch_size": config.optim.batch_size,
        "grad_accum_steps": config.optim.grad_accum_steps,
        "corruption_robust": config.corruption_robust,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, output_path)


def finetune_timm_classifier(
    config: FinetuneConfig,
    data_dir: Path,
    val_pool: ImagePool,
    output_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministically fine-tune a ``timm`` model on CIFAR-10 train and save checkpoint.

    Args:
        config: Fine-tuning hyperparameters.
        data_dir: CIFAR-10 data directory.
        val_pool: Validation pool used strictly for post-training clean accuracy check.
        output_path: Destination ``.pt`` checkpoint path.
        device: Target CUDA or CPU device.

    Returns:
        Summary dictionary with clean validation accuracy and config metadata.

    """
    seed_everything(config.seed)
    timm_name = TIMM_MODEL_MAP[config.model_name]
    model = timm.create_model(timm_name, pretrained=True, num_classes=NUM_CLASSES).to(device)
    mean, std = _resolve_timm_norm(model)
    interp = "bicubic" if config.model_name.startswith("vit_") else "bilinear"
    spec = PreprocessSpec(input_size=VIT_IMAGE_SIZE, mean=mean, std=std, interpolation=interp)

    train_ds = _CifarFinetuneDataset(
        load_cifar10_train_dataset(data_dir),
        preprocess=spec,
        corruption_robust=config.corruption_robust,
        seed=config.seed,
    )
    loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        train_ds,
        batch_size=config.optim.batch_size,
        shuffle=True,
        num_workers=config.optim.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(config.seed),
    )
    _train_epochs(model, train_ds, loader, config, device)

    wrapper = ClassifierWrapper(config.model_name, model, device, spec)
    val_acc = evaluate_clean_accuracy(wrapper, val_pool, batch_size=64)
    _save_finetuned_checkpoint(model, config, timm_name, val_acc, output_path)
    return {
        "model_name": config.model_name,
        "val_clean_acc": round(val_acc, 6),
        "checkpoint": str(output_path),
    }


def compute_source_cache(
    wrapper: ClassifierWrapper,
    pool: ImagePool,
    batch_size: int = 50,
) -> SourceCache:
    """Compute black-box softmax outputs, predictions, DeepGini, and Margin on a pool.

    Args:
        wrapper: Black-box MUT wrapper.
        pool: Source image pool.
        batch_size: Batch size for inference.

    Returns:
        Computed ``SourceCache``.

    """
    probs = wrapper.predict_probs(pool.images, batch_size=batch_size)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    u_gini = (1.0 - np.sum(probs * probs, axis=1)).astype(np.float32)
    sorted_probs = np.sort(probs, axis=1)
    u_margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).astype(np.float32)
    return SourceCache(probs=probs, preds=preds, u_gini=u_gini, u_margin=u_margin)


def save_source_cache(cache: SourceCache, path: Path) -> None:
    """Save a ``SourceCache`` to ``.npz``.

    Args:
        cache: Source cache object.
        path: Output ``.npz`` path.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        probs=cache.probs,
        preds=cache.preds,
        u_gini=cache.u_gini,
        u_margin=cache.u_margin,
    )


def load_source_cache(path: Path) -> SourceCache:
    """Load a ``SourceCache`` from ``.npz``.

    Args:
        path: Input ``.npz`` path.

    Returns:
        Loaded ``SourceCache``.

    """
    data = np.load(path)
    return SourceCache(
        probs=data["probs"].astype(np.float32),
        preds=data["preds"].astype(np.int64),
        u_gini=data["u_gini"].astype(np.float32),
        u_margin=data["u_margin"].astype(np.float32),
    )
