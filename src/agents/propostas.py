from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

AlgoritmoBusca = Literal["bfs", "ucs", "astar"]
CriterioPrioridadeSaude = Literal["mais_proximos", "mais_infectados"]

ALGORITMOS_BUSCA_VALIDOS: frozenset[str] = frozenset({"bfs", "ucs", "astar"})
CRITERIOS_PRIORIDADE_SAUDE_VALIDOS: frozenset[str] = frozenset(
    {"mais_proximos", "mais_infectados"}
)

_TOLERANCIA_FINANCEIRA = 1e-9


# ---------------------------------------------------------------------------
# Observações (Ambiente -> Secretários) — Passo 1 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservacaoBase:
    """Campos comuns às observações recebidas pelos secretários."""

    turno: int


@dataclass(frozen=True)
class ObservacaoAlimentacao(ObservacaoBase):
    """Observação parcial do Secretário da Alimentação (totalmente observável)."""

    fome: dict[str, float]
    seguranca: dict[str, int]
    regioes_com_deposito: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ObservacaoSaude(ObservacaoBase):
    """Observação parcial do Secretário da Saúde (nunca contém infectados reais)."""

    notificados: dict[str, float]
    p_notif: dict[str, float] | None = None
    regioes_com_posto: frozenset[str] = field(default_factory=frozenset)
    dist_posto: dict[str, float] | None = None
    doses_aplicadas_anterior: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# Estimativas internas (Saúde) — Passo 2 do turno
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EstimativaSaude:
    """Snapshot das estimativas internas da Saúde após o Passo 2."""

    turno: int
    p_notif: dict[str, float]
    novos_est: dict[str, float]
    infectados_est: dict[str, float]
    suscetiveis_est: dict[str, float]
    imunes_est: dict[str, float]
    infectados_est_reg: dict[str, float]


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
    cestas_previstas: dict[str, float] = field(default_factory=dict)
    custo_por_regiao: dict[str, float] = field(default_factory=dict)
    custo_ciclo: dict[str, float] = field(default_factory=dict)
    custo_ciclo_dep: dict[str, float] = field(default_factory=dict)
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
    """Proposta consolidada do Secretário da Saúde com detalhamento por região."""

    por_regiao: dict[str, PropostaSaudeRegiao]
    infectados_est: dict[str, float] = field(default_factory=dict)
    novos_est: dict[str, float] = field(default_factory=dict)
    suscetiveis_est: dict[str, float] = field(default_factory=dict)
    imunes_est: dict[str, float] = field(default_factory=dict)
    p_notif: dict[str, float] = field(default_factory=dict)

    @property
    def pedido(self) -> dict[str, float]:
        """Mapa P_r por região."""
        return {r: p.pedido for r, p in self.por_regiao.items()}

    @property
    def med_previsto(self) -> dict[str, float]:
        """Mapa M_r por região."""
        return {r: p.med_previsto for r, p in self.por_regiao.items()}

    @property
    def transp_previsto(self) -> dict[str, float]:
        """Mapa T_r por região."""
        return {r: p.transp_previsto for r, p in self.por_regiao.items()}

    @property
    def dist_rota(self) -> dict[str, float]:
        """Mapa dist_rota_r por região."""
        return {r: p.dist_rota for r, p in self.por_regiao.items()}

    @property
    def dist_rota_posto(self) -> dict[str, float]:
        """Mapa dist_rota_posto_r por região (para payback do posto)."""
        return {r: p.dist_rota_posto for r, p in self.por_regiao.items()}

    @property
    def transp_min(self) -> dict[str, float]:
        """Mapa T_min por região."""
        return {r: p.transp_min for r, p in self.por_regiao.items()}

    @property
    def infectados_est_reg(self) -> dict[str, float]:
        """Mapa de infectados estimados (I_hat_r) por região."""
        return {r: p.infectados_est_reg for r, p in self.por_regiao.items()}

    @property
    def infectados_est_total(self) -> float:
        return sum(p.infectados_est_reg for p in self.por_regiao.values())

    @property
    def custo_total(self) -> float:
        return sum(p.pedido for p in self.por_regiao.values())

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
    `reserva_regional` permite ao prefeito forçar entregas em regiões que o
    secretário tenderia a sacrificar para minimizar custos.
    """

    verba_total: float
    reserva_regional: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verba_total < -_TOLERANCIA_FINANCEIRA:
            raise ValueError(f"verba_total negativa: {self.verba_total}")
        for regiao, valor in self.reserva_regional.items():
            if valor < -_TOLERANCIA_FINANCEIRA:
                raise ValueError(
                    f"reserva_regional negativa para {regiao}: {valor}"
                )
        soma_reservas = sum(self.reserva_regional.values())
        if soma_reservas > self.verba_total + _TOLERANCIA_FINANCEIRA:
            raise ValueError(
                f"Soma das reservas regionais ({soma_reservas:.2f}) excede "
                f"verba_total ({self.verba_total:.2f})."
            )

    @property
    def verba_livre(self) -> float:
        return max(0.0, self.verba_total - sum(self.reserva_regional.values()))


@dataclass(frozen=True)
class AlocacaoSaude:
    """Verba enviada pelo prefeito ao Secretário da Saúde (V_r por região)."""

    verba_saude: dict[str, float]

    def __post_init__(self) -> None:
        for regiao, valor in self.verba_saude.items():
            if valor < -_TOLERANCIA_FINANCEIRA:
                raise ValueError(f"verba_saude negativa para {regiao}: {valor}")

    @property
    def verba_total(self) -> float:
        return sum(self.verba_saude.values())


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

    cestas: dict[str, float] = field(default_factory=dict)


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
    doses: dict[str, float] = field(default_factory=dict)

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

    doses: dict[str, float] = field(default_factory=dict)
    por_regiao: dict[str, ExecucaoSaudeRegiao] = field(default_factory=dict)