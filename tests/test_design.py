"""Testes para SurveyDesign."""

import numpy as np
import pandas as pd
import pytest

from pymc_esic import SurveyDesign


@pytest.fixture
def simple_data():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "y": rng.normal(5, 2, n),
        "x": rng.normal(0, 1, n),
        "peso": rng.uniform(0.5, 3.0, n),
        "estrato": rng.choice(["A", "B", "C"], n),
        "psu": rng.choice(range(20), n),
    })


def test_design_sem_pesos(simple_data):
    design = SurveyDesign(data=simple_data)
    assert np.allclose(design.weights, 1.0)
    assert design.effective_n == len(simple_data)
    assert design.design_effect == pytest.approx(1.0)


def test_design_com_pesos(simple_data):
    design = SurveyDesign(data=simple_data, weight="peso")
    w = simple_data["peso"].values
    expected_eff = w.sum() ** 2 / (w ** 2).sum()
    assert design.effective_n == pytest.approx(expected_eff, rel=1e-6)
    assert design.n == len(simple_data)


def test_normalized_weights_media_um(simple_data):
    design = SurveyDesign(data=simple_data, weight="peso")
    assert np.mean(design.normalized_weights) == pytest.approx(1.0, rel=1e-10)


def test_design_estrato_psu(simple_data):
    design = SurveyDesign(data=simple_data, weight="peso", stratum="estrato", psu="psu")
    assert design.n_strata == 3
    assert design.n_psu == 20
    assert design.strata_values is not None
    assert design.psu_values is not None


def test_psu_integer_index(simple_data):
    design = SurveyDesign(data=simple_data, psu="psu")
    idx = design.psu_integer_index()
    assert idx.min() == 0
    assert idx.max() == design.n_psu - 1
    assert len(idx) == len(simple_data)


def test_stratum_integer_index(simple_data):
    design = SurveyDesign(data=simple_data, stratum="estrato")
    idx = design.stratum_integer_index()
    assert idx.min() == 0
    assert idx.max() == design.n_strata - 1


def test_coluna_invalida_lanca_erro(simple_data):
    with pytest.raises(ValueError, match="coluna_inexistente"):
        SurveyDesign(data=simple_data, weight="coluna_inexistente")


def test_summary_retorna_dict(simple_data):
    design = SurveyDesign(data=simple_data, weight="peso", stratum="estrato", psu="psu")
    s = design.summary()
    assert "n" in s
    assert "n_efetivo" in s
    assert "efeito_delineamento" in s
    assert s["n_estratos"] == 3
    assert s["n_psu"] == 20


def test_repr(simple_data):
    design = SurveyDesign(data=simple_data, weight="peso", stratum="estrato")
    assert "SurveyDesign" in repr(design)
