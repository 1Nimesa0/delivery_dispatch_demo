# -*- coding: utf-8 -*-
"""DBSCAN outlier filtering and K-Medoids clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn_extra.cluster import KMedoids

from .config import DBSCAN_EPS, DBSCAN_MIN_SAMPLES, K_MEDOIDS


def run_dbscan(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    coords = orders[["lat", "lon"]].values
    db = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        metric="manhattan",
    )
    labels = db.fit_predict(coords)

    mask_in = labels != -1
    inliers = orders.loc[mask_in].copy().reset_index(drop=True)
    outliers = orders.loc[~mask_in].copy().reset_index(drop=True)
    return inliers, outliers, labels


def run_kmedoids(
    inliers: pd.DataFrame,
    distance_matrix: np.ndarray,
    k: int = K_MEDOIDS,
) -> tuple[np.ndarray, np.ndarray, KMedoids]:
    n = len(inliers)
    if n < k:
        k = max(1, n)

    model = KMedoids(
        n_clusters=k,
        metric="precomputed",
        method="pam",
        random_state=42,
    )
    cluster_labels = model.fit_predict(distance_matrix)
    medoid_indices = model.medoid_indices_
    return medoid_indices, cluster_labels, model


def get_medoid_orders(inliers: pd.DataFrame, medoid_indices: np.ndarray) -> pd.DataFrame:
    return inliers.iloc[medoid_indices].copy().reset_index(drop=True)
