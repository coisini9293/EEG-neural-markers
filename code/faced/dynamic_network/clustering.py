"""发现集标准化、降维、状态数选择和固定状态映射。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class StateModel:
    """只由发现集拟合的状态模型。"""

    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    label_map: np.ndarray
    raw_centroids: np.ndarray

    @property
    def n_states(self) -> int:
        """返回状态数。"""
        return int(self.kmeans.n_clusters)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """把新被试窗口映射到固定状态编号。"""
        reduced = self.pca.transform(self.scaler.transform(features))
        original = self.kmeans.predict(reduced)
        return self.label_map[original]


def _candidate_row(
    reduced: np.ndarray,
    k: int,
    seed: int,
    silhouette_sample_size: int,
) -> tuple[dict[str, float], KMeans]:
    """拟合一个候选 K 并计算无标签选择指标。"""
    model = KMeans(n_clusters=k, n_init=20, random_state=seed, max_iter=500)
    labels = model.fit_predict(reduced)
    counts = np.bincount(labels, minlength=k)
    score = silhouette_score(
        reduced,
        labels,
        sample_size=min(silhouette_sample_size, len(reduced)),
        random_state=seed,
    )
    row = {
        "k": float(k),
        "silhouette": float(score),
        "minimum_occupancy": float(counts.min() / counts.sum()),
        "inertia": float(model.inertia_),
    }
    return row, model


def fit_state_model(
    features: np.ndarray,
    k_min: int,
    k_max: int,
    seed: int,
    max_components: int = 30,
    minimum_state_occupancy: float = 0.02,
    silhouette_sample_size: int = 5_000,
) -> tuple[StateModel, list[dict[str, float]], float]:
    """仅用发现集拟合并按 silhouette 选择状态数。"""
    if features.ndim != 2 or len(features) < 100:
        raise ValueError("发现集窗口特征不足")
    if not 2 <= k_min <= k_max:
        raise ValueError("K 范围不合法")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    n_components = min(max_components, scaled.shape[0] - 1, scaled.shape[1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    reduced = pca.fit_transform(scaled)

    candidates = [
        _candidate_row(reduced, k, seed, silhouette_sample_size)
        for k in range(k_min, k_max + 1)
    ]
    eligible = [
        pair
        for pair in candidates
        if pair[0]["minimum_occupancy"] >= minimum_state_occupancy
    ]
    if not eligible:
        raise RuntimeError("所有候选 K 都产生了过小状态")
    best_row, best_kmeans = max(eligible, key=lambda pair: pair[0]["silhouette"])

    original_centroids = scaler.inverse_transform(
        pca.inverse_transform(best_kmeans.cluster_centers_)
    )
    order = np.argsort(original_centroids.mean(axis=1))
    label_map = np.empty(len(order), dtype=np.int64)
    label_map[order] = np.arange(len(order), dtype=np.int64)
    sorted_centroids = original_centroids[order]
    model = StateModel(
        scaler=scaler,
        pca=pca,
        kmeans=best_kmeans,
        label_map=label_map,
        raw_centroids=sorted_centroids,
    )
    explained = float(pca.explained_variance_ratio_.sum())
    rows = [pair[0] for pair in candidates]
    if int(best_row["k"]) != model.n_states:
        raise RuntimeError("状态数选择内部不一致")
    return model, rows, explained
