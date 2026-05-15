"""SurveyDesign: encapsula o delineamento amostral (pesos, estratos, PSUs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class SurveyDesign:
    """
    Especificação do delineamento amostral complexo.

    Parameters
    ----------
    data : pd.DataFrame
        Dados da pesquisa.
    weight : str, optional
        Nome da coluna de pesos amostrais.
    stratum : str, optional
        Nome da coluna de estratos.
    psu : str, optional
        Nome da coluna de unidades primárias de amostragem (PSUs/conglomerados).
    fpc : str, optional
        Nome da coluna de fator de correção para população finita (N_stratum).
    """

    data: pd.DataFrame
    weight: Optional[str] = None
    stratum: Optional[str] = None
    psu: Optional[str] = None
    fpc: Optional[str] = None

    def __post_init__(self) -> None:
        for attr, col in [("weight", self.weight), ("stratum", self.stratum),
                          ("psu", self.psu), ("fpc", self.fpc)]:
            if col is not None and col not in self.data.columns:
                raise ValueError(f"Coluna '{col}' não encontrada nos dados (parâmetro '{attr}').")

    # ------------------------------------------------------------------
    # Pesos
    # ------------------------------------------------------------------

    @property
    def weights(self) -> np.ndarray:
        """Pesos amostrais brutos (1 se não especificado)."""
        if self.weight is None:
            return np.ones(len(self.data), dtype="float64")
        return self.data[self.weight].to_numpy(dtype="float64")

    @property
    def normalized_weights(self) -> np.ndarray:
        """Pesos normalizados com média 1 — usados na pseudo-verossimilhança."""
        w = self.weights
        return w / w.mean()

    # ------------------------------------------------------------------
    # Propriedades do delineamento
    # ------------------------------------------------------------------

    @property
    def n(self) -> int:
        """Tamanho da amostra observada."""
        return len(self.data)

    @property
    def effective_n(self) -> float:
        """Tamanho efetivo de amostra de Kish: (Σwᵢ)² / Σwᵢ²."""
        w = self.weights
        return float(w.sum() ** 2 / (w ** 2).sum())

    @property
    def design_effect(self) -> float:
        """Efeito do delineamento (DEFF) por pesos desiguais: n·Σwᵢ² / (Σwᵢ)²."""
        w = self.weights
        return float(self.n * (w ** 2).sum() / w.sum() ** 2)

    # ------------------------------------------------------------------
    # Identificadores de estrato e PSU
    # ------------------------------------------------------------------

    @property
    def strata_values(self) -> Optional[np.ndarray]:
        if self.stratum is None:
            return None
        return self.data[self.stratum].to_numpy()

    @property
    def psu_values(self) -> Optional[np.ndarray]:
        if self.psu is None:
            return None
        return self.data[self.psu].to_numpy()

    def psu_integer_index(self) -> Optional[np.ndarray]:
        """Retorna índices inteiros (0-based) para os PSUs."""
        vals = self.psu_values
        if vals is None:
            return None
        unique = np.unique(vals)
        return np.searchsorted(unique, vals)

    def stratum_integer_index(self) -> Optional[np.ndarray]:
        """Retorna índices inteiros (0-based) para os estratos."""
        vals = self.strata_values
        if vals is None:
            return None
        unique = np.unique(vals)
        return np.searchsorted(unique, vals)

    @property
    def n_strata(self) -> Optional[int]:
        if self.stratum is None:
            return None
        return int(self.data[self.stratum].nunique())

    @property
    def n_psu(self) -> Optional[int]:
        if self.psu is None:
            return None
        return int(self.data[self.psu].nunique())

    # ------------------------------------------------------------------
    # Resumo
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Retorna resumo das propriedades do delineamento."""
        w = self.weights
        return {
            "n": self.n,
            "n_efetivo": round(self.effective_n, 1),
            "efeito_delineamento": round(self.design_effect, 3),
            "peso_min": float(w.min()),
            "peso_max": float(w.max()),
            "peso_medio": float(w.mean()),
            "n_estratos": self.n_strata,
            "n_psu": self.n_psu,
        }

    def __repr__(self) -> str:
        s = self.summary()
        parts = [f"SurveyDesign(n={s['n']}, n_efetivo={s['n_efetivo']}, deff={s['efeito_delineamento']}"]
        if self.stratum:
            parts.append(f"estrato='{self.stratum}'({s['n_estratos']})")
        if self.psu:
            parts.append(f"psu='{self.psu}'({s['n_psu']})")
        if self.weight:
            parts.append(f"peso='{self.weight}'")
        return ", ".join(parts) + ")"
