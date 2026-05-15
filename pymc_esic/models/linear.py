"""Regressão linear Bayesiana ponderada para dados de amostragem complexa."""

from __future__ import annotations

import numpy as np
import pymc as pm

from ..design import SurveyDesign
from ..model import SurveyModel
from ..results import SurveyResults


def weighted_linear_regression(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    prior_intercept: tuple[float, float] = (0.0, 10.0),
    prior_beta: tuple[float, float] = (0.0, 10.0),
    prior_sigma: float = 1.0,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão linear Bayesiana com pseudo-verossimilhança ponderada.

    O modelo é:
        yᵢ ~ Normal(αᵢ + Xᵢβ, σ)
        com log-verossimilhança multiplicada por wᵢ (peso normalizado)

    Parameters
    ----------
    design : SurveyDesign
        Delineamento amostral (pesos, estratos, PSUs).
    X : array (n, k)
        Matriz de covariáveis (sem intercepto).
    y : array (n,)
        Variável resposta contínua.
    prior_intercept : (mu, sigma)
        Hiperparâmetros da prior Normal para o intercepto.
    prior_beta : (mu, sigma)
        Hiperparâmetros da prior Normal para os coeficientes.
    prior_sigma : float
        Taxa da prior Exponential para σ.
    draws, tune : int
        Número de amostras e iterações de aquecimento.

    Returns
    -------
    SurveyResults
    """
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape

    with SurveyModel(design) as m:
        intercept = pm.Normal("intercept", mu=prior_intercept[0], sigma=prior_intercept[1])
        beta = pm.Normal("beta", mu=prior_beta[0], sigma=prior_beta[1], shape=k)
        sigma = pm.Exponential("sigma", lam=prior_sigma)

        mu = intercept + pm.math.dot(X, beta)
        m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)


def weighted_linear_regression_stratified(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão linear com interceptos aleatórios por estrato.

    Requer design.stratum definido.
    """
    if design.stratum is None:
        raise ValueError("'design.stratum' deve ser definido para o modelo estratificado.")

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]

    strata_idx = design.stratum_integer_index()
    n_strata = design.n_strata

    with SurveyModel(design) as m:
        # Hiperprior dos interceptos por estrato
        mu_alpha = pm.Normal("mu_alpha", 0, 10)
        sigma_alpha = pm.Exponential("sigma_alpha", 1)
        alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, shape=n_strata)

        beta = pm.Normal("beta", 0, 10, shape=X.shape[1])
        sigma = pm.Exponential("sigma", 1)

        mu = alpha[strata_idx] + pm.math.dot(X, beta)
        m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)
