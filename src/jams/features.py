# Copyright (c) 2026 JAMS Authors.
"""Black-box ResNet-18 feature extraction, 32-d PCA projection, m_x, and k-NN index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as nn_func
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from torch import nn
from torchvision import models

if TYPE_CHECKING:
    from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_IMAGE_SIZE = 224
PCA_DIM = 32
DEFAULT_KNN = 10
KNN_CHUNK_SIZE = 512


@dataclass(frozen=True)
class PoolFeatures:
    """Cached 32-d embeddings, validation median distance, and k-NN indices."""

    embeddings: np.ndarray
    median_dist: float
    knn_indices: np.ndarray
    pca_components: np.ndarray
    pca_mean: np.ndarray


def _build_resnet18_extractor(device: torch.device) -> nn.Module:
    """Load frozen ImageNet-pretrained ResNet-18 with identity classification head."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(requires_grad=False)
    return model.to(device)


def extract_resnet18_embeddings(
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract L2-normalized 512-d ResNet-18 embeddings for canonical ``[0, 1]`` images.

    Args:
        images: Float32 tensor of shape ``(N, 3, 32, 32)`` in ``[0, 1]``.
        device: Torch device for inference.
        batch_size: Forward pass batch size.

    Returns:
        L2-normalized float32 numpy array of shape ``(N, 512)``.

    """
    model = _build_resnet18_extractor(device)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    chunks: list[np.ndarray] = []
    num_images = int(images.shape[0])
    with torch.no_grad():
        for start in range(0, num_images, batch_size):
            batch = images[start : start + batch_size].to(device=device, dtype=torch.float32)
            resized = nn_func.interpolate(
                batch,
                size=(FEATURE_IMAGE_SIZE, FEATURE_IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            normalized = (resized - mean) / std
            feats = model(normalized)
            norms = torch.linalg.vector_norm(feats, ord=2, dim=1, keepdim=True).clamp(min=1e-12)
            chunks.append((feats / norms).cpu().numpy().astype(np.float32))

    return np.concatenate(chunks, axis=0)


def fit_pca_and_median_distance(
    val_raw_embeddings: np.ndarray,
    n_components: int = PCA_DIM,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit PCA strictly on ``val_pool`` embeddings and compute ``m_x``.

    Args:
        val_raw_embeddings: L2-normalized embeddings of shape ``(N_val, D)``.
        n_components: Target PCA dimensionality (default 32).
        random_state: Deterministic seed for PCA.

    Returns:
        Tuple of ``(val_projected, pca_components, pca_mean, median_dist)``.

    """
    effective_components = min(
        n_components, val_raw_embeddings.shape[0], val_raw_embeddings.shape[1]
    )
    pca = PCA(
        n_components=effective_components,
        svd_solver="full",
        random_state=random_state,
    )
    val_projected = pca.fit_transform(val_raw_embeddings).astype(np.float32)
    pairwise = pdist(val_projected, metric="euclidean")
    median_dist = float(np.median(pairwise)) if pairwise.size > 0 else 1.0
    return (
        val_projected,
        pca.components_.astype(np.float32),
        pca.mean_.astype(np.float32),
        median_dist,
    )


def project_with_pca(
    raw_embeddings: np.ndarray,
    pca_components: np.ndarray,
    pca_mean: np.ndarray,
) -> np.ndarray:
    """Project raw embeddings using fitted PCA parameters.

    Args:
        raw_embeddings: Array of shape ``(N, D)``.
        pca_components: PCA components of shape ``(K, D)``.
        pca_mean: PCA mean vector of shape ``(D,)``.

    Returns:
        Projected float32 array of shape ``(N, K)``.

    """
    centered = raw_embeddings.astype(np.float32) - pca_mean.astype(np.float32)
    return (centered @ pca_components.astype(np.float32).T).astype(np.float32)


def _knn_chunk(
    emb64: np.ndarray,
    sq_norms: np.ndarray,
    start: int,
    end: int,
    k_eff: int,
) -> np.ndarray:
    """Compute exact top-``k_eff`` nearest neighbor indices for rows ``[start, end)``."""
    dists_sq = sq_norms[start:end] + sq_norms.T - 2.0 * (emb64[start:end] @ emb64.T)
    for local_i, global_i in enumerate(range(start, end)):
        dists_sq[local_i, global_i] = np.inf
    part = np.argpartition(dists_sq, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(end - start)[:, None]
    order = np.argsort(dists_sq[row_idx, part], axis=1, kind="mergesort")
    return part[row_idx, order]


def compute_knn_indices(embeddings: np.ndarray, k_nn: int = DEFAULT_KNN) -> np.ndarray:
    """Compute exact ``k_nn`` nearest neighbors by Euclidean distance, excluding self.

    Args:
        embeddings: Float32 array of shape ``(N, D)``.
        k_nn: Number of nearest neighbors per item.

    Returns:
        Int64 array of shape ``(N, k_eff)`` where ``k_eff = min(k_nn, N - 1)``.

    """
    num_items = int(embeddings.shape[0])
    k_eff = min(k_nn, max(num_items - 1, 0))
    if k_eff == 0:
        return np.empty((num_items, 0), dtype=np.int64)

    emb64 = embeddings.astype(np.float64)
    sq_norms = np.sum(emb64 * emb64, axis=1, keepdims=True)
    result = np.empty((num_items, k_eff), dtype=np.int64)
    for start in range(0, num_items, KNN_CHUNK_SIZE):
        end = min(start + KNN_CHUNK_SIZE, num_items)
        result[start:end] = _knn_chunk(emb64, sq_norms, start, end, k_eff)
    return result


def save_feature_bundle(
    output_dir: Path,
    val_features: PoolFeatures,
    eval_features: PoolFeatures,
) -> None:
    """Persist validation and evaluation feature caches to disk.

    Args:
        output_dir: Target directory (e.g., ``artifacts/features``).
        val_features: Validation pool features.
        eval_features: Evaluation pool features.

    """
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "pca_model.npz",
        components=val_features.pca_components,
        mean=val_features.pca_mean,
    )
    np.savez(
        output_dir / "val_pool_features.npz",
        embeddings=val_features.embeddings,
        knn_indices=val_features.knn_indices,
    )
    np.savez(
        output_dir / "eval_pool_features.npz",
        embeddings=eval_features.embeddings,
        knn_indices=eval_features.knn_indices,
    )
    meta: dict[str, Any] = {
        "median_dist": val_features.median_dist,
        "pca_dim": int(val_features.embeddings.shape[1]),
        "val_size": int(val_features.embeddings.shape[0]),
        "eval_size": int(eval_features.embeddings.shape[0]),
        "k_nn": int(eval_features.knn_indices.shape[1]),
    }
    (output_dir / "features_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_pool_features(features_dir: Path, pool_key: str) -> PoolFeatures:
    """Load cached ``PoolFeatures`` for ``'val_pool'`` or ``'eval_pool'``.

    Args:
        features_dir: Directory containing saved feature files.
        pool_key: Either ``'val_pool'`` or ``'eval_pool'``.

    Returns:
        Loaded ``PoolFeatures`` object.

    """
    meta = json.loads((features_dir / "features_meta.json").read_text(encoding="utf-8"))
    pca_npz = np.load(features_dir / "pca_model.npz")
    pool_npz = np.load(features_dir / f"{pool_key}_features.npz")
    return PoolFeatures(
        embeddings=pool_npz["embeddings"].astype(np.float32),
        median_dist=float(meta["median_dist"]),
        knn_indices=pool_npz["knn_indices"].astype(np.int64),
        pca_components=pca_npz["components"].astype(np.float32),
        pca_mean=pca_npz["mean"].astype(np.float32),
    )
