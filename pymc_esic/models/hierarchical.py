"""Modelos hierárquicos Bayesianos para amostragem complexa (MRP e multinível)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

from ..design import SurveyDesign
from ..model import SurveyModel
from ..results import SurveyResults


def hierarchical_linear_psu(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão linear multinível com efeitos aleatórios de PSU.

    Estrutura do modelo:
        α_psu[j] ~ Normal(μ_α, σ_α)   — intercepto por PSU
        yᵢ ~ Normal(α_psu[psuᵢ] + Xᵢβ, σ)
        verossimilhança ponderada por wᵢ

    Requer design.psu definido.
    """
    if design.psu is None:
        raise ValueError("'design.psu' deve ser definido.")

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]

    psu_idx = design.psu_integer_index()
    n_psu = design.n_psu

    with SurveyModel(design) as m:
        mu_alpha = pm.Normal("mu_alpha", 0, 10)
        sigma_alpha = pm.Exponential("sigma_alpha", 1)

        # Parametrização não-centrada
        z_alpha = pm.Normal("z_alpha", 0, 1, shape=n_psu)
        alpha = pm.Deterministic("alpha", mu_alpha + z_alpha * sigma_alpha)

        beta = pm.Normal("beta", 0, 10, shape=X.shape[1])
        sigma = pm.Exponential("sigma", 1)

        mu = alpha[psu_idx] + pm.math.dot(X, beta)
        m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)


def hierarchical_linear_crossed(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão linear com efeitos cruzados: estrato e PSU.

    Requer design.stratum e design.psu definidos.
    """
    if design.stratum is None or design.psu is None:
        raise ValueError("'design.stratum' e 'design.psu' devem ser definidos.")

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]

    strata_idx = design.stratum_integer_index()
    psu_idx = design.psu_integer_index()

    with SurveyModel(design) as m:
        # Efeito de estrato
        sigma_strat = pm.Exponential("sigma_strat", 1)
        z_strat = pm.Normal("z_strat", 0, 1, shape=design.n_strata)
        alpha_strat = pm.Deterministic("alpha_strat", z_strat * sigma_strat)

        # Efeito de PSU
        sigma_psu = pm.Exponential("sigma_psu", 1)
        z_psu = pm.Normal("z_psu", 0, 1, shape=design.n_psu)
        alpha_psu = pm.Deterministic("alpha_psu", z_psu * sigma_psu)

        intercept = pm.Normal("intercept", 0, 10)
        beta = pm.Normal("beta", 0, 10, shape=X.shape[1])
        sigma = pm.Exponential("sigma", 1)

        mu = intercept + alpha_strat[strata_idx] + alpha_psu[psu_idx] + pm.math.dot(X, beta)
        m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)


def mrp_model(
    design: SurveyDesign,
    y: np.ndarray,
    cell_var: str,
    pop_counts: pd.Series,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> tuple[SurveyResults, float]:
    """
    Regressão multinível com pós-estratificação (MRP).

    Ajusta um modelo hierárquico por célula demográfica e pós-estratifica
    usando contagens populacionais para obter estimativa representativa.

    Parameters
    ----------
    design : SurveyDesign
        Delineamento amostral.
    y : array (n,)
        Desfecho binário (0/1).
    cell_var : str
        Coluna em design.data com o identificador da célula demográfica.
    pop_counts : pd.Series
        Contagens populacionais por célula (index = valores de cell_var).

    Returns
    -------
    (SurveyResults, float)
        Resultados MCMC e estimativa pós-estratificada da proporção populacional.
    """
    y = np.asarray(y, dtype="float64")
    cells = design.data[cell_var].to_numpy()
    unique_cells = np.unique(cells)
    cell_idx = np.searchsorted(unique_cells, cells)
    n_cells = len(unique_cells)

    # Contagens populacionais alinhadas às células únicas
    pop = np.array([pop_counts.get(c, 0) for c in unique_cells], dtype="float64")
    pop_share = pop / pop.sum()  # proporção de cada célula na população

    with SurveyModel(design) as m:
        mu_cell = pm.Normal("mu_cell", 0, 10)
        sigma_cell = pm.Exponential("sigma_cell", 1)
        z_cell = pm.Normal("z_cell", 0, 1, shape=n_cells)
        alpha_cell = pm.Deterministic("alpha_cell", mu_cell + z_cell * sigma_cell)

        p_cell = pm.math.invlogit(alpha_cell)
        m.weighted_bernoulli("y", p=p_cell[cell_idx], observed=y)

        # Estimativa populacional pós-estratificada como Deterministic
        pm.Deterministic("p_pop", pm.math.dot(pop_share, p_cell))

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    results = SurveyResults(trace=trace, design=design, model=m)
    p_pop_samples = trace.posterior["p_pop"].values.ravel()
    p_pop_estimate = float(p_pop_samples.mean())

    return results, p_pop_estimate
