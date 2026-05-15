"""Regressão logística Bayesiana ponderada para dados de amostragem complexa."""

from __future__ import annotations

import numpy as np
import pymc as pm

from ..design import SurveyDesign
from ..model import SurveyModel
from ..results import SurveyResults


def weighted_logistic_regression(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    prior_intercept: tuple[float, float] = (0.0, 10.0),
    prior_beta: tuple[float, float] = (0.0, 10.0),
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão logística Bayesiana com pseudo-verossimilhança ponderada.

    O modelo é:
        yᵢ ~ Bernoulli(pᵢ)
        logit(pᵢ) = α + Xᵢβ
        com log-verossimilhança multiplicada por wᵢ (peso normalizado)

    Parameters
    ----------
    design : SurveyDesign
        Delineamento amostral.
    X : array (n, k)
        Covariáveis (sem intercepto).
    y : array (n,)
        Desfecho binário (0/1).
    prior_intercept : (mu, sigma)
        Prior Normal para o intercepto.
    prior_beta : (mu, sigma)
        Prior Normal para os coeficientes.

    Returns
    -------
    SurveyResults
    """
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]
    k = X.shape[1]

    with SurveyModel(design) as m:
        intercept = pm.Normal("intercept", mu=prior_intercept[0], sigma=prior_intercept[1])
        beta = pm.Normal("beta", mu=prior_beta[0], sigma=prior_beta[1], shape=k)

        logit_p = intercept + pm.math.dot(X, beta)
        p = pm.math.invlogit(logit_p)

        m.weighted_bernoulli("y", p=p, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)


def weighted_logistic_regression_multilevel(
    design: SurveyDesign,
    X: np.ndarray,
    y: np.ndarray,
    draws: int = 1000,
    tune: int = 1000,
    **sample_kwargs,
) -> SurveyResults:
    """
    Regressão logística multinível com interceptos aleatórios por PSU.

    Útil para dados com conglomerados: captura a correlação intraclasse (ICC)
    enquanto mantém os pesos amostrais na verossimilhança.

    Requer design.psu definido.
    """
    if design.psu is None:
        raise ValueError("'design.psu' deve ser definido para o modelo multinível.")

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if X.ndim == 1:
        X = X[:, None]

    psu_idx = design.psu_integer_index()
    n_psu = design.n_psu

    with SurveyModel(design) as m:
        # Hiperpriors
        mu_psu = pm.Normal("mu_psu", 0, 10)
        sigma_psu = pm.Exponential("sigma_psu", 1)

        # Interceptos aleatórios por PSU (parametrização não-centrada para melhor mixing)
        z_psu = pm.Normal("z_psu", 0, 1, shape=n_psu)
        alpha_psu = pm.Deterministic("alpha_psu", mu_psu + z_psu * sigma_psu)

        beta = pm.Normal("beta", 0, 10, shape=X.shape[1])

        logit_p = alpha_psu[psu_idx] + pm.math.dot(X, beta)
        p = pm.math.invlogit(logit_p)

        m.weighted_bernoulli("y", p=p, observed=y)

        trace = m.sample(draws=draws, tune=tune, **sample_kwargs)

    return SurveyResults(trace=trace, design=design, model=m)
