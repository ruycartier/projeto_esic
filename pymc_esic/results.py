"""SurveyResults: resumo posterior com consciência de delineamento amostral."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .design import SurveyDesign


class SurveyResults:
    """
    Container para resultados MCMC com informações do delineamento amostral.

    Attributes
    ----------
    trace : arviz.InferenceData
        Amostras posteriores.
    design : SurveyDesign
        Delineamento amostral usado no ajuste.
    model : SurveyModel
        Modelo ajustado.
    """

    def __init__(self, trace, design: SurveyDesign, model=None) -> None:
        self.trace = trace
        self.design = design
        self.model = model

    # ------------------------------------------------------------------
    # Resumos posteriores
    # ------------------------------------------------------------------

    def summary(self, var_names: Optional[list[str]] = None, **kwargs):
        """
        Tabela de resumo posterior via ArviZ.

        Exclui automaticamente os Potentials internos (wlogp_*).
        """
        import arviz as az

        if var_names is None:
            # Filtra variáveis internas de ponderação
            all_vars = list(self.trace.posterior.data_vars)
            var_names = [v for v in all_vars if not v.startswith("wlogp_")]

        return az.summary(self.trace, var_names=var_names, **kwargs)

    def plot_posterior(self, var_names: Optional[list[str]] = None, **kwargs):
        """Gráfico da distribuição posterior (ArviZ)."""
        import arviz as az

        if var_names is None:
            all_vars = list(self.trace.posterior.data_vars)
            var_names = [v for v in all_vars if not v.startswith("wlogp_")]

        return az.plot_posterior(self.trace, var_names=var_names, **kwargs)

    def plot_trace(self, var_names: Optional[list[str]] = None, **kwargs):
        """Trace plot das cadeias MCMC."""
        import arviz as az

        if var_names is None:
            all_vars = list(self.trace.posterior.data_vars)
            var_names = [v for v in all_vars if not v.startswith("wlogp_")]

        return az.plot_trace(self.trace, var_names=var_names, **kwargs)

    def posterior_mean(self, var_name: str) -> np.ndarray:
        """Média posterior de uma variável."""
        return self.trace.posterior[var_name].values.mean(axis=(0, 1))

    def credible_interval(self, var_name: str, hdi_prob: float = 0.94) -> np.ndarray:
        """Intervalo de credibilidade HDI (ArviZ)."""
        import arviz as az
        return az.hdi(self.trace.posterior[var_name], hdi_prob=hdi_prob)

    # ------------------------------------------------------------------
    # Propriedades do delineamento
    # ------------------------------------------------------------------

    @property
    def effective_n(self) -> float:
        """Tamanho efetivo de amostra de Kish."""
        return self.design.effective_n

    @property
    def design_effect(self) -> float:
        """Efeito do delineamento (DEFF) por pesos desiguais."""
        return self.design.design_effect

    def design_summary(self) -> dict:
        """Resumo do delineamento amostral."""
        return self.design.summary()

    # ------------------------------------------------------------------
    # Diagnósticos MCMC
    # ------------------------------------------------------------------

    def diagnostics(self) -> dict:
        """
        Diagnósticos básicos das cadeias MCMC.

        Retorna r_hat máximo, ESS mínimo e número de divergências.
        """
        import arviz as az

        summary = az.summary(self.trace)
        divergences = int(
            self.trace.sample_stats["diverging"].values.sum()
            if "diverging" in self.trace.sample_stats
            else 0
        )
        return {
            "r_hat_max": float(summary["r_hat"].max()),
            "ess_bulk_min": float(summary["ess_bulk"].min()),
            "ess_tail_min": float(summary["ess_tail"].min()),
            "divergencias": divergences,
        }

    def __repr__(self) -> str:
        diag = self.diagnostics()
        return (
            f"SurveyResults("
            f"r_hat_max={diag['r_hat_max']:.3f}, "
            f"divergencias={diag['divergencias']}, "
            f"n_efetivo={self.effective_n:.0f}, "
            f"deff={self.design_effect:.3f})"
        )
