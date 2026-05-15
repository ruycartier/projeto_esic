"""SurveyModel: wrapper de pm.Model com suporte a pseudo-verossimilhança ponderada."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .design import SurveyDesign


def weighted_potential(name: str, dist, observed: np.ndarray, weights: np.ndarray) -> None:
    """
    Adiciona pseudo-verossimilhança ponderada ao modelo PyMC ativo.

    Implementa: Σᵢ wᵢ · log p(yᵢ | θ)
    onde wᵢ são pesos normalizados (média = 1).

    Parameters
    ----------
    name : str
        Nome do Potential no modelo.
    dist : pytensor distribution
        Distribuição PyMC criada com pm.Xxx.dist(...).
    observed : np.ndarray
        Dados observados.
    weights : np.ndarray
        Pesos normalizados (shape = observed.shape[0]).
    """
    y = pt.as_tensor_variable(np.asarray(observed, dtype="float64"))
    w = pt.as_tensor_variable(np.asarray(weights, dtype="float64"))
    loglike = pm.logp(dist, y)
    pm.Potential(f"wlogp_{name}", pt.sum(w * loglike))


class SurveyModel:
    """
    Contexto PyMC com consciência de delineamento amostral.

    Uso básico
    ----------
    >>> with SurveyModel(design) as m:
    ...     beta = pm.Normal("beta", 0, 10, shape=k)
    ...     sigma = pm.Exponential("sigma", 1)
    ...     mu = pm.math.dot(X, beta)
    ...     m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)
    ...
    ... trace = m.sample(draws=1000, tune=500)
    """

    def __init__(self, design: SurveyDesign, **model_kwargs) -> None:
        self.design = design
        self._model = pm.Model(**model_kwargs)
        self._w = design.normalized_weights

    # ------------------------------------------------------------------
    # Protocolo de contexto — delega para pm.Model
    # ------------------------------------------------------------------

    def __enter__(self) -> "SurveyModel":
        self._model.__enter__()
        return self

    def __exit__(self, *args) -> bool:
        return self._model.__exit__(*args)

    # ------------------------------------------------------------------
    # Verossimilhanças ponderadas
    # ------------------------------------------------------------------

    def weighted_normal(self, name: str, mu, sigma, observed: np.ndarray) -> None:
        """Pseudo-verossimilhança Normal ponderada."""
        dist = pm.Normal.dist(mu=mu, sigma=sigma)
        weighted_potential(name, dist, observed, self._w)

    def weighted_bernoulli(self, name: str, p, observed: np.ndarray) -> None:
        """Pseudo-verossimilhança Bernoulli ponderada (desfecho binário)."""
        dist = pm.Bernoulli.dist(p=p)
        weighted_potential(name, dist, np.asarray(observed, dtype="float64"), self._w)

    def weighted_poisson(self, name: str, mu, observed: np.ndarray) -> None:
        """Pseudo-verossimilhança Poisson ponderada (contagens)."""
        dist = pm.Poisson.dist(mu=mu)
        weighted_potential(name, dist, np.asarray(observed, dtype="float64"), self._w)

    def weighted_observed(self, name: str, dist, observed: np.ndarray) -> None:
        """
        Pseudo-verossimilhança genérica ponderada.

        Parameters
        ----------
        dist : distribuição PyMC (pm.Xxx.dist(...))
            Qualquer distribuição criada com o método .dist().
        """
        weighted_potential(name, dist, observed, self._w)

    # ------------------------------------------------------------------
    # Amostragem
    # ------------------------------------------------------------------

    def sample(self, draws: int = 1000, tune: int = 1000, **kwargs):
        """Executa pm.sample no modelo interno."""
        return pm.sample(draws=draws, tune=tune, model=self._model, **kwargs)

    def sample_prior_predictive(self, **kwargs):
        return pm.sample_prior_predictive(model=self._model, **kwargs)

    def sample_posterior_predictive(self, trace, **kwargs):
        return pm.sample_posterior_predictive(trace, model=self._model, **kwargs)

    # ------------------------------------------------------------------
    # Acesso ao modelo PyMC subjacente
    # ------------------------------------------------------------------

    @property
    def model(self) -> pm.Model:
        """Acesso direto ao pm.Model interno."""
        return self._model

    def __repr__(self) -> str:
        return f"SurveyModel({self.design!r})"
