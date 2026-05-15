"""
pymc_esic — Inferência Bayesiana para Estimação com Amostragem Complexa

Principais componentes
----------------------
SurveyDesign
    Especifica o delineamento amostral: pesos, estratos e PSUs.

SurveyModel
    Contexto PyMC com pseudo-verossimilhança ponderada automática.

SurveyResults
    Wrapper do trace MCMC com diagnósticos e propriedades de delineamento.

Modelos prontos
---------------
weighted_linear_regression         Regressão linear ponderada
weighted_linear_regression_stratified  Linear com interceptos por estrato
weighted_logistic_regression       Regressão logística ponderada
weighted_logistic_regression_multilevel  Logística com efeitos de PSU
hierarchical_linear_psu            Linear multinível com efeitos de PSU
hierarchical_linear_crossed        Linear com efeitos cruzados estrato×PSU
mrp_model                          Multinível com pós-estratificação (MRP)

Utilitários
-----------
normalize_weights, trim_weights, effective_n, design_effect_weights,
intraclass_correlation, design_effect_cluster, finite_population_correction,
weight_summary
"""

from .design import SurveyDesign
from .model import SurveyModel, weighted_potential
from .results import SurveyResults
from .models import (
    weighted_linear_regression,
    weighted_linear_regression_stratified,
    weighted_logistic_regression,
    weighted_logistic_regression_multilevel,
    hierarchical_linear_psu,
    hierarchical_linear_crossed,
    mrp_model,
)
from .utils import (
    normalize_weights,
    trim_weights,
    effective_n,
    design_effect_weights,
    intraclass_correlation,
    design_effect_cluster,
    finite_population_correction,
    weight_summary,
)

__version__ = "0.1.0"
__all__ = [
    "SurveyDesign",
    "SurveyModel",
    "SurveyResults",
    "weighted_potential",
    # Modelos
    "weighted_linear_regression",
    "weighted_linear_regression_stratified",
    "weighted_logistic_regression",
    "weighted_logistic_regression_multilevel",
    "hierarchical_linear_psu",
    "hierarchical_linear_crossed",
    "mrp_model",
    # Utilitários
    "normalize_weights",
    "trim_weights",
    "effective_n",
    "design_effect_weights",
    "intraclass_correlation",
    "design_effect_cluster",
    "finite_population_correction",
    "weight_summary",
]
