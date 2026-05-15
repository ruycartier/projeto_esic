"""Testes para funções utilitárias."""

import numpy as np
import pytest

from pymc_esic.utils import (
    normalize_weights,
    trim_weights,
    effective_n,
    design_effect_weights,
    intraclass_correlation,
    finite_population_correction,
    weight_summary,
)


def test_normalize_weights():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    wn = normalize_weights(w)
    assert np.mean(wn) == pytest.approx(1.0)
    assert np.allclose(wn, w / w.mean())


def test_normalize_weights_uniformes():
    w = np.ones(100)
    assert np.allclose(normalize_weights(w), 1.0)


def test_trim_weights():
    rng = np.random.default_rng(0)
    w = rng.exponential(1, 1000)
    w_trim = trim_weights(w, quantile=0.95)
    assert w_trim.max() <= np.quantile(w, 0.95) + 1e-10
    assert len(w_trim) == len(w)


def test_effective_n_uniformes():
    w = np.ones(100)
    assert effective_n(w) == pytest.approx(100.0)


def test_effective_n_desiguais():
    w = np.array([1.0, 100.0])
    # (101)^2 / (1 + 10000) = 10201/10001 ≈ 1.02
    assert effective_n(w) < 2.0
    assert effective_n(w) > 1.0


def test_design_effect_uniformes():
    w = np.ones(50)
    assert design_effect_weights(w) == pytest.approx(1.0)


def test_design_effect_desiguais():
    w = np.array([1.0, 2.0, 3.0])
    deff = design_effect_weights(w)
    assert deff > 1.0


def test_intraclass_correlation_sem_clusters():
    rng = np.random.default_rng(1)
    # ICC próxima de zero: dados sem estrutura de cluster
    y = rng.normal(0, 1, 300)
    cluster_ids = np.repeat(np.arange(30), 10)
    icc = intraclass_correlation(y, cluster_ids)
    assert 0.0 <= icc <= 1.0


def test_intraclass_correlation_com_clusters_fortes():
    rng = np.random.default_rng(2)
    n_clusters = 20
    # Dados com forte efeito de cluster
    cluster_means = rng.normal(0, 5, n_clusters)
    cluster_ids = np.repeat(np.arange(n_clusters), 10)
    y = cluster_means[cluster_ids] + rng.normal(0, 0.1, n_clusters * 10)
    icc = intraclass_correlation(y, cluster_ids)
    assert icc > 0.5  # ICC alta com clusters pronunciados


def test_finite_population_correction():
    fpc = finite_population_correction(n=100, N=1000)
    assert fpc == pytest.approx(np.sqrt(1 - 100 / 1000))
    # n = N → fpc = 0
    assert finite_population_correction(100, 100) == pytest.approx(0.0)


def test_weight_summary_keys():
    w = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    s = weight_summary(w)
    for key in ["n", "min", "mediana", "media", "max", "cv", "n_efetivo", "deff_pesos"]:
        assert key in s
    assert s["n"] == 5
