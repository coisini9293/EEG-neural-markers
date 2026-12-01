"""状态拟合、稳定性检验与连续轴降级。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from self_network_states.connectivity import WindowFeature, mean_cofluctuation


@dataclass(frozen=True)
class StateModel:
    """固定状态模型。"""

    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    label_map: np.ndarray
    raw_centroids: np.ndarray
    mode: str  # "discrete" | "continuous"

    @property
    def n_states(self) -> int:
        return int(self.kmeans.n_clusters) if self.mode == "discrete" else 1

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.mode == "continuous":
            raise RuntimeError("连续轴模型不输出离散标签")
        reduced = self.pca.transform(self.scaler.transform(features))
        original = self.kmeans.predict(reduced)
        return self.label_map[original]


@dataclass(frozen=True)
class StabilityResult:
    """状态稳定性摘要。"""

    mode: str
    mean_centroid_correlation: float
    min_centroid_correlation: float
    mean_ari: float
    occupancy_stability: float
    half_split_correlation: float
    surrogate_exceedance: float
    details: dict[str, object]


def _fit_kmeans(
    features: np.ndarray,
    n_states: int,
    seed: int,
) -> tuple[StandardScaler, PCA, KMeans, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    n_components = min(20, scaled.shape[0] - 1, scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    reduced = pca.fit_transform(scaled)
    kmeans = KMeans(n_clusters=n_states, n_init=20, random_state=seed, max_iter=500)
    labels = kmeans.fit_predict(reduced)
    centroids = scaler.inverse_transform(pca.inverse_transform(kmeans.cluster_centers_))
    order = np.argsort(centroids.mean(axis=1))
    label_map = np.empty(len(order), dtype=np.int64)
    label_map[order] = np.arange(len(order), dtype=np.int64)
    return scaler, pca, kmeans, label_map, centroids[order]


def fit_state_model(features: np.ndarray, n_states: int, seed: int) -> StateModel:
    """拟合离散状态模型。"""
    if features.ndim != 2 or features.shape[0] < 20:
        raise ValueError("窗口特征不足")
    scaler, pca, kmeans, label_map, centroids = _fit_kmeans(features, n_states, seed)
    return StateModel(
        scaler=scaler,
        pca=pca,
        kmeans=kmeans,
        label_map=label_map,
        raw_centroids=centroids,
        mode="discrete",
    )


def continuous_axis_model(features: np.ndarray) -> StateModel:
    """降级为连续共波动轴的占位模型。"""
    dummy = KMeans(n_clusters=1, n_init=1, random_state=0)
    dummy.cluster_centers_ = np.zeros((1, 1))
    return StateModel(
        scaler=StandardScaler().fit(features),
        pca=PCA(n_components=1).fit(StandardScaler().fit_transform(features)),
        kmeans=dummy,
        label_map=np.array([0], dtype=np.int64),
        raw_centroids=np.mean(features, axis=0, keepdims=True),
        mode="continuous",
    )


def _aligned_centroid_correlation(a: np.ndarray, b: np.ndarray) -> float:
    correlations = [
        float(np.corrcoef(a[index], b[index])[0, 1]) for index in range(len(a))
    ]
    return float(np.nanmean(correlations))


def evaluate_stability(
    windows: list[WindowFeature],
    n_states: int,
    seeds: tuple[int, ...],
    min_centroid_correlation: float,
    min_occupancy_stability: float,
    rng: np.random.Generator,
) -> tuple[StateModel, StabilityResult]:
    """多种子、分半与替代检验；不达标则降级连续轴。"""
    features = np.stack([window.feature for window in windows])
    base = fit_state_model(features, n_states, seeds[0])
    base_labels = base.predict(features)

    centroid_corrs: list[float] = []
    aris: list[float] = []
    occupancy_vecs: list[np.ndarray] = []
    for seed in seeds:
        model = fit_state_model(features, n_states, seed)
        labels = model.predict(features)
        centroid_corrs.append(
            _aligned_centroid_correlation(base.raw_centroids, model.raw_centroids)
        )
        aris.append(float(adjusted_rand_score(base_labels, labels)))
        occupancy_vecs.append(np.bincount(labels, minlength=n_states) / len(labels))

    occupancy_mat = np.stack(occupancy_vecs)
    occupancy_stability = float(
        1.0 - np.mean(np.std(occupancy_mat, axis=0) / (np.mean(occupancy_mat, axis=0) + 1e-12))
    )
    occupancy_stability = float(np.clip(occupancy_stability, 0.0, 1.0))

    # 分半：按窗口奇偶
    even = features[0::2]
    odd = features[1::2]
    if len(even) >= 10 and len(odd) >= 10:
        model_even = fit_state_model(even, n_states, seeds[0])
        model_odd = fit_state_model(odd, n_states, seeds[0])
        half_corr = _aligned_centroid_correlation(
            model_even.raw_centroids,
            model_odd.raw_centroids,
        )
    else:
        half_corr = float("nan")

    # 相位随机化替代：打乱边维保持边际
    observed_sep = float(
        np.linalg.norm(base.raw_centroids[0] - base.raw_centroids[1])
    )
    exceed = 0
    n_surrogates = 50
    for _ in range(n_surrogates):
        surrogate = features.copy()
        for col in range(surrogate.shape[1]):
            rng.shuffle(surrogate[:, col])
        try:
            model = fit_state_model(surrogate, n_states, seeds[0])
            sep = float(np.linalg.norm(model.raw_centroids[0] - model.raw_centroids[1]))
            if sep >= observed_sep:
                exceed += 1
        except ValueError:
            exceed += 1
    surrogate_exceedance = (exceed + 1) / (n_surrogates + 1)

    mean_centroid = float(np.nanmean(centroid_corrs))
    min_centroid = float(np.nanmin(centroid_corrs))
    mean_ari = float(np.nanmean(aris))
    discrete_ok = (
        mean_centroid >= min_centroid_correlation
        and occupancy_stability >= min_occupancy_stability
        and mean_ari >= 0.5
        and (np.isnan(half_corr) or half_corr >= 0.5)
    )
    mode = "discrete" if discrete_ok else "continuous"
    model = base if discrete_ok else continuous_axis_model(features)
    result = StabilityResult(
        mode=mode,
        mean_centroid_correlation=mean_centroid,
        min_centroid_correlation=min_centroid,
        mean_ari=mean_ari,
        occupancy_stability=occupancy_stability,
        half_split_correlation=float(half_corr),
        surrogate_exceedance=float(surrogate_exceedance),
        details={
            "centroid_correlations": centroid_corrs,
            "aris": aris,
            "observed_centroid_separation": observed_sep,
            "n_windows": int(len(features)),
        },
    )
    return model, result


def assign_window_states(
    windows: list[WindowFeature],
    model: StateModel,
) -> list[dict[str, object]]:
    """给每个窗口分配状态或连续轴分数。"""
    features = np.stack([window.feature for window in windows])
    rows: list[dict[str, object]] = []
    if model.mode == "discrete":
        labels = model.predict(features)
        for window, label in zip(windows, labels):
            rows.append(
                {
                    "subject_id": window.subject_id,
                    "stage_name": window.stage_name,
                    "start_second": window.start_second,
                    "end_second": window.end_second,
                    "state": int(label),
                    "cofluctuation": mean_cofluctuation(window.feature),
                }
            )
    else:
        for window in windows:
            score = mean_cofluctuation(window.feature)
            rows.append(
                {
                    "subject_id": window.subject_id,
                    "stage_name": window.stage_name,
                    "start_second": window.start_second,
                    "end_second": window.end_second,
                    "state": -1,
                    "cofluctuation": score,
                }
            )
    return rows
