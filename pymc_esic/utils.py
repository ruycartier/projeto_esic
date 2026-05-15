"""Utilitários para análise de pesos e efeito de delineamento amostral."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Normaliza pesos para média = 1."""
    w = np.asarray(weights, dtype="float64")
    return w / w.mean()


def trim_weights(weights: np.ndarray, quantile: float = 0.99) -> np.ndarray:
    """
    Apara pesos extremos (weight trimming) para reduzir variância.

    Valores acima do quantil especificado são truncados nesse limite.
    """
    w = np.asarray(weights, dtype="float64")
    limit = np.quantile(w, quantile)
    return np.minimum(w, limit)


def effective_n(weights: np.ndarray) -> float:
    """Tamanho efetivo de amostra de Kish: (Σwᵢ)² / Σwᵢ²."""
    w = np.asarray(weights, dtype="float64")
    return float(w.sum() ** 2 / (w ** 2).sum())


def design_effect_weights(weights: np.ndarray) -> float:
    """Efeito de delineamento por pesos desiguais: n·Σwᵢ² / (Σwᵢ)²."""
    w = np.asarray(weights, dtype="float64")
    n = len(w)
    return float(n * (w ** 2).sum() / w.sum() ** 2)


def intraclass_correlation(y: np.ndarray, cluster_ids: np.ndarray) -> float:
    """
    Estima a correlação intraclasse (ICC) via ANOVA de um fator.

    ICC = (MSB - MSW) / (MSB + (n̄ - 1)·MSW)

    onde MSB = variância entre conglomerados, MSW = variância dentro.
    """
    y = np.asarray(y, dtype="float64")
    clusters = np.unique(cluster_ids)
    k = len(clusters)
    n = len(y)

    grand_mean = y.mean()
    cluster_means = np.array([y[cluster_ids == c].mean() for c in clusters])
    cluster_sizes = np.array([np.sum(cluster_ids == c) for c in clusters])

    # Média harmônica dos tamanhos
    n_bar = n / k

    ss_between = np.sum(cluster_sizes * (cluster_means - grand_mean) ** 2)
    ss_within = np.sum([(y[cluster_ids == c] - cluster_means[i]) ** 2
                        for i, c in enumerate(clusters)])

    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n - k)

    icc = (ms_between - ms_within) / (ms_between + (n_bar - 1) * ms_within)
    return float(np.clip(icc, 0.0, 1.0))


def design_effect_cluster(cluster_ids: np.ndarray, icc: float) -> float:
    """
    Efeito de delineamento por conglomeração: 1 + (n̄ - 1)·ICC.

    Parameters
    ----------
    cluster_ids : array
        Identificadores de PSU/conglomerado para cada observação.
    icc : float
        Correlação intraclasse estimada.
    """
    sizes = pd.Series(cluster_ids).value_counts().values
    n_bar = sizes.mean()
    return float(1 + (n_bar - 1) * icc)


def finite_population_correction(n: int, N: int) -> float:
    """
    Fator de correção para população finita: sqrt(1 - n/N).

    Multiplica o erro padrão quando a fração amostral n/N > 5%.
    """
    return float(np.sqrt(1 - n / N))


def weight_summary(weights: np.ndarray) -> dict:
    """Resumo descritivo dos pesos amostrais."""
    w = np.asarray(weights, dtype="float64")
    return {
        "n": len(w),
        "min": float(w.min()),
        "p25": float(np.percentile(w, 25)),
        "mediana": float(np.median(w)),
        "media": float(w.mean()),
        "p75": float(np.percentile(w, 75)),
        "max": float(w.max()),
        "cv": float(w.std() / w.mean()),
        "n_efetivo": effective_n(w),
        "deff_pesos": design_effect_weights(w),
    }
