"""Testes de integração para SurveyModel e modelos ponderados."""

import numpy as np
import pandas as pd
import pytest

from pymc_esic import SurveyDesign, SurveyModel
from pymc_esic import weighted_linear_regression, weighted_logistic_regression


@pytest.fixture
def survey_data():
    """Dados sintéticos com delineamento complexo."""
    rng = np.random.default_rng(42)
    n = 300
    n_psu = 15

    psu = rng.choice(range(n_psu), n)
    strato = np.where(psu < 8, "Sul", "Norte")
    peso = rng.uniform(1.0, 4.0, n)

    x = rng.normal(0, 1, n)
    y_cont = 2.0 + 1.5 * x + rng.normal(0, 0.5, n)
    y_bin = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(0.5 + 0.8 * x)))).astype(int)

    df = pd.DataFrame({
        "x": x,
        "y_cont": y_cont,
        "y_bin": y_bin,
        "peso": peso,
        "psu": psu,
        "estrato": strato,
    })
    return df


def test_survey_model_context(survey_data):
    """SurveyModel deve funcionar como contexto PyMC."""
    import pymc as pm

    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_cont"].values

    with SurveyModel(design) as m:
        beta = pm.Normal("beta", 0, 10, shape=1)
        intercept = pm.Normal("intercept", 0, 10)
        sigma = pm.Exponential("sigma", 1)
        mu = intercept + pm.math.dot(X, beta)
        m.weighted_normal("y", mu=mu, sigma=sigma, observed=y)

    # Modelo deve ser construído sem erros
    assert m.model is not None
    # Deve conter o Potential de ponderação
    pot_names = [v.name for v in m.model.potentials]
    assert any("wlogp_y" in n for n in pot_names)


def test_linear_regression_coeficientes(survey_data):
    """Coeficientes devem estar próximos dos valores verdadeiros (β=1.5, α=2.0)."""
    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_cont"].values

    results = weighted_linear_regression(
        design, X, y, draws=500, tune=500,
        progressbar=False, target_accept=0.9,
    )

    beta_mean = float(np.asarray(results.posterior_mean("beta")).ravel()[0])
    intercept_mean = float(np.asarray(results.posterior_mean("intercept")).ravel()[0])

    assert abs(beta_mean - 1.5) < 0.3
    assert abs(intercept_mean - 2.0) < 0.3


def test_logistic_regression_roda(survey_data):
    """Regressão logística ponderada deve rodar sem erros."""
    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_bin"].values

    results = weighted_logistic_regression(
        design, X, y, draws=300, tune=300,
        progressbar=False,
    )

    assert results.trace is not None
    assert "beta" in results.trace.posterior
    assert "intercept" in results.trace.posterior


def test_results_summary(survey_data):
    """SurveyResults.summary() deve retornar DataFrame sem variáveis internas."""
    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_cont"].values

    results = weighted_linear_regression(
        design, X, y, draws=300, tune=300, progressbar=False,
    )

    summ = results.summary()
    assert "beta" in summ.index.tolist() or any("beta" in i for i in summ.index.tolist())
    # Variáveis internas de ponderação não devem aparecer
    assert not any("wlogp" in str(i) for i in summ.index.tolist())


def test_results_diagnostics(survey_data):
    """Diagnósticos básicos devem retornar r_hat e ESS."""
    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_cont"].values

    results = weighted_linear_regression(
        design, X, y, draws=500, tune=500, progressbar=False,
    )

    diag = results.diagnostics()
    assert "r_hat_max" in diag
    assert "ess_bulk_min" in diag
    assert diag["r_hat_max"] < 1.1  # convergência razoável


def test_design_effect_em_results(survey_data):
    """SurveyResults deve expor DEFF e N efetivo do delineamento."""
    design = SurveyDesign(data=survey_data, weight="peso")
    X = survey_data[["x"]].values
    y = survey_data["y_cont"].values

    results = weighted_linear_regression(
        design, X, y, draws=200, tune=200, progressbar=False,
    )

    assert results.effective_n < results.design.n
    assert results.design_effect > 1.0
