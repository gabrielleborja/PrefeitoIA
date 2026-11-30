from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

AlgoritmoBusca = Literal["bfs", "ucs", "astar"]
CriterioPrioridadeSaude = Literal["mais_proximos", "mais_infectados"]

ALGORITMOS_BUSCA_VALIDOS: frozenset[str] = frozenset({"bfs", "ucs", "astar"})
CRITERIOS_PRIORIDADE_SAUDE_VALIDOS: frozenset[str] = frozenset(
    {"mais_proximos", "mais_infectados"}
)

_TOLERANCIA_FINANCEIRA = 1e-9


def _array_vazio() -> np.ndarray:
    return np.zeros(0, dtype=float)


# ---------------------------------------------------------------------------
# Observações (Ambiente -> Secretários) — Passo 1 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservacaoBase:
    """Campos comuns às observações recebidas pelos secretários."""

    turno: int


@dataclass(frozen=True)
class ObservacaoAlimentacao(ObservacaoBase):
    """Observação do Secretário da Alimentação (arrays na ordem de cidade.ids / cidade.regioes)."""

    fome: np.ndarray
    seguranca: np.ndarray
    deposito: np.ndarray


@dataclass(frozen=True)
class ObservacaoSaude(ObservacaoBase):
    """Observação parcial do Secretário da Saúde (nunca contém infectados reais)."""

    notificados: np.ndarray
    p_notif: np.ndarray
    posto: np.ndarray
    doses_aplicadas_anterior: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Estimativas internas (Saúde) — Passo 2 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EstimativaSaude:
    """Snapshot das estimativas internas da Saúde após o Passo 2."""

    turno: int
    p_notif: np.ndarray
    novos_est: np.ndarray
    infectados_est: np.ndarray
    suscetiveis_est: np.ndarray
    imunes_est: np.ndarray
    infectados_est_reg: np.ndarray


# ---------------------------------------------------------------------------
# Propostas (Secretários -> Prefeito) — Passo 3 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropostaBase:
    """Contrato mínimo de qualquer proposta enviada ao prefeito."""

    turno: int

    @property
    def custo_total(self) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class PropostaAlimentacao(PropostaBase):
    """
    Proposta do Secretário da Alimentação com o custo mínimo para manter
    a fome média F <= F_max no turno.
    """

    custo_cestas: float
    custo_transporte: float
    dist_rota: float
    cestas_previstas: np.ndarray = field(default_factory=_array_vazio)
    custo_por_regiao: np.ndarray = field(default_factory=_array_vazio)
    custo_ciclo: np.ndarray = field(default_factory=_array_vazio)
    custo_ciclo_dep: np.ndarray = field(default_factory=_array_vazio)
    fome_media_atual: float = 0.0
    fome_media_projetada: float = 0.0
    bairros_criticos: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.custo_cestas < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"custo_cestas não pode ser negativo: {self.custo_cestas}")
        if self.custo_transporte < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"custo_transporte não pode ser negativo: {self.custo_transporte}"
            )
        if self.dist_rota < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"dist_rota não pode ser negativa: {self.dist_rota}")

    @property
    def custo_minimo(self) -> float:
        """Custo mínimo proposto: cestas * preco_cesta + custo_km * dist_rota."""
        return self.custo_cestas + self.custo_transporte

    @property
    def custo_total(self) -> float:
        return self.custo_minimo


@dataclass(frozen=True)
class PropostaSaudeRegiao:
    """
    Proposta da Saúde para uma região r:
      M_r = infectados_est_reg * preco_med
      T_r = custo_km * dist_rota
      P_r = M_r + T_r
    """

    regiao: str
    infectados_est_reg: float
    med_previsto: float
    transp_previsto: float
    dist_rota: float
    dist_rota_posto: float = 0.0
    transp_min: float = 0.0
    bairros_alvo: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.infectados_est_reg < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"infectados_est_reg negativo em {self.regiao}: {self.infectados_est_reg}"
            )
        if self.med_previsto < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"med_previsto negativo em {self.regiao}: {self.med_previsto}"
            )
        if self.transp_previsto < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"transp_previsto negativo em {self.regiao}: {self.transp_previsto}"
            )
        if self.dist_rota < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"dist_rota negativa em {self.regiao}: {self.dist_rota}")
        if self.dist_rota_posto < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"dist_rota_posto negativa em {self.regiao}: {self.dist_rota_posto}"
            )
        if self.transp_min < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"transp_min negativo em {self.regiao}: {self.transp_min}")

    @property
    def pedido(self) -> float:
        """Pedido total da região (P_r = M_r + T_r)."""
        return self.med_previsto + self.transp_previsto


@dataclass(frozen=True)
class PropostaSaude(PropostaBase):
    """Proposta consolidada do Secretário da Saúde (arrays na ordem de cidade.ids / cidade.regioes)."""

    por_regiao: tuple[PropostaSaudeRegiao, ...]
    infectados_est: np.ndarray = field(default_factory=_array_vazio)
    novos_est: np.ndarray = field(default_factory=_array_vazio)
    suscetiveis_est: np.ndarray = field(default_factory=_array_vazio)
    imunes_est: np.ndarray = field(default_factory=_array_vazio)
    p_notif: np.ndarray = field(default_factory=_array_vazio)

    @property
    def pedido(self) -> np.ndarray:
        """Array P_r na ordem de cidade.regioes."""
        return np.array([p.pedido for p in self.por_regiao], dtype=float)

    @property
    def med_previsto(self) -> np.ndarray:
        """Array M_r na ordem de cidade.regioes."""
        return np.array([p.med_previsto for p in self.por_regiao], dtype=float)

    @property
    def transp_previsto(self) -> np.ndarray:
        """Array T_r na ordem de cidade.regioes."""
        return np.array([p.transp_previsto for p in self.por_regiao], dtype=float)

    @property
    def dist_rota(self) -> np.ndarray:
        """Array dist_rota_r na ordem de cidade.regioes."""
        return np.array([p.dist_rota for p in self.por_regiao], dtype=float)

    @property
    def dist_rota_posto(self) -> np.ndarray:
        """Array dist_rota_posto_r na ordem de cidade.regioes (para payback do posto)."""
        return np.array([p.dist_rota_posto for p in self.por_regiao], dtype=float)

    @property
    def transp_min(self) -> np.ndarray:
        """Array T_min na ordem de cidade.regioes."""
        return np.array([p.transp_min for p in self.por_regiao], dtype=float)

    @property
    def infectados_est_reg(self) -> np.ndarray:
        """Array de infectados estimados (I_hat_r) na ordem de cidade.regioes."""
        return np.array([p.infectados_est_reg for p in self.por_regiao], dtype=float)

    @property
    def infectados_est_total(self) -> float:
        return float(self.infectados_est_reg.sum())

    @property
    def custo_total(self) -> float:
        return float(self.pedido.sum())

    @property
    def pedido_total(self) -> float:
        return self.custo_total


# ---------------------------------------------------------------------------
# Alocações (Prefeito -> Secretários) — Passo 4 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlocacaoAlimentacao:
    """
    Verba enviada pelo prefeito ao Secretário da Alimentação.
    `reserva_regional` (array de shape (n_regioes,)) permite ao prefeito forçar
    entregas em regiões que o secretário tenderia a sacrificar para minimizar custos.
    """

    verba_total: float
    reserva_regional: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.verba_total < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"verba_total negativa: {self.verba_total}")
        if self.reserva_regional is not None:
            reserva = np.asarray(self.reserva_regional, dtype=float)
            if reserva.ndim != 1:
                raise ValueError(
                    f"reserva_regional deve ser 1D, recebeu shape {reserva.shape}"
                )
            if np.any(reserva < -_TOLERANCIA_FINANCEIRA):
                raise ValueError(f"reserva_regional contém valor negativo: {reserva}")
            soma_reservas = float(reserva.sum())
            if soma_reservas > self.verba_total + _TOLERANCIA_FINANCEIRA:
                raise ValueError(
                    f"Soma das reservas regionais ({soma_reservas:.2f}) excede "
                    f"verba_total ({self.verba_total:.2f})."
                )
            object.__setattr__(self, "reserva_regional", reserva)

    @property
    def verba_livre(self) -> float:
        soma = 0.0 if self.reserva_regional is None else float(self.reserva_regional.sum())
        return max(0.0, self.verba_total - soma)


@dataclass(frozen=True)
class AlocacaoSaude:
    """Verba enviada pelo prefeito ao Secretário da Saúde (V_r na ordem de cidade.regioes)."""

    verba_saude: np.ndarray

    def __post_init__(self) -> None:
        verba = np.asarray(self.verba_saude, dtype=float)
        if verba.ndim != 1:
            raise ValueError(f"verba_saude deve ser 1D, recebeu shape {verba.shape}")
        if np.any(verba < -_TOLERANCIA_FINANCEIRA):
            raise ValueError(f"verba_saude contém valor negativo: {verba}")
        object.__setattr__(self, "verba_saude", verba)

    @property
    def verba_total(self) -> float:
        return float(self.verba_saude.sum())


# ---------------------------------------------------------------------------
# Resultados de Execução (Secretários -> Ambiente / Simulador / UI) — Passo 5
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoExecucaoBase:
    """Contrato comum do retorno de execução de qualquer secretário."""

    turno: int
    verba_recebida: float
    gasto_insumo: float
    gasto_transporte: float
    rotas: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.verba_recebida < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"verba_recebida negativa: {self.verba_recebida}")
        if self.gasto_insumo < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"gasto_insumo negativo: {self.gasto_insumo}")
        if self.gasto_transporte < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"gasto_transporte negativo: {self.gasto_transporte}")
        if self.gasto_total > self.verba_recebida + _TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"Gasto total ({self.gasto_total:.4f}) excedeu a verba "
                f"recebida ({self.verba_recebida:.4f})."
            )

    @property
    def gasto_total(self) -> float:
        return self.gasto_insumo + self.gasto_transporte

    @property
    def sobra_devolvida(self) -> float:
        """Sobras de insumo e transporte devolvidas ao saldo da prefeitura."""
        return max(0.0, self.verba_recebida - self.gasto_total)


@dataclass(frozen=True)
class ResultadoExecucaoAlimentacao(ResultadoExecucaoBase):
    """Ações e custos efetivos do Secretário da Alimentação no turno."""

    cestas: np.ndarray = field(default_factory=_array_vazio)


@dataclass(frozen=True)
class ExecucaoSaudeRegiao:
    """Detalhamento da execução proporcional com piso de transporte na região r."""

    regiao: str
    verba_recebida: float
    razao: float
    med_exec: float
    transp_exec: float
    transp_min: float
    gasto_med: float
    gasto_transporte: float
    rota: Any = None
    doses: np.ndarray = field(default_factory=_array_vazio)

    @property
    def gasto_total(self) -> float:
        return self.gasto_med + self.gasto_transporte

    @property
    def sobra_med(self) -> float:
        return max(0.0, self.med_exec - self.gasto_med)

    @property
    def sobra_transporte(self) -> float:
        return max(0.0, self.transp_exec - self.gasto_transporte)

    @property
    def sobra_total(self) -> float:
        return max(0.0, self.verba_recebida - self.gasto_total)


@dataclass(frozen=True)
class ResultadoExecucaoSaude(ResultadoExecucaoBase):
    """Ações e custos efetivos do Secretário da Saúde no turno."""

    doses: np.ndarray = field(default_factory=_array_vazio)
    por_regiao: tuple[ExecucaoSaudeRegiao, ...] = ()
