from dataclasses import dataclass, field
import copy
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any, Self

import numpy as np

from src.environment.cidade import Cidade
from src.environment.instalacoes import TIPOS_INSTALACAO, TipoInstalacao
from src.environment.state import CityState

from .propostas import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
    PropostaAlimentacao,
    PropostaSaude,
)

PREFEITOS_VALIDOS = ("reativo", "guloso", "nivel3", "oraculo")
PARAMETROS_OCULTOS_DOENCA = frozenset({"beta0", "acoplamento_fome", "contagio_vizinhos"})

_TOL = 1e-9


def _filtrar_params_publicos(params: Any) -> SimpleNamespace | None:
    """Remove parâmetros epidemiológicos ocultos para preservar observabilidade parcial."""
    if params is None:
        return None
    if isinstance(params, dict):
        itens = params.items()
    else:
        itens = (
            (nome, getattr(params, nome))
            for nome in dir(params)
            if not nome.startswith("_") and not callable(getattr(params, nome))
        )
    return SimpleNamespace(
        **{k: v for k, v in itens if k not in PARAMETROS_OCULTOS_DOENCA}
    )


@dataclass(frozen=True)
class EscolhaObra:
    tipo: TipoInstalacao
    regiao: str
    custo_estimado: float = 0.0

    def __post_init__(self) -> None:
        if self.tipo not in TIPOS_INSTALACAO:
            raise ValueError(f"Tipo de obra inválido: {self.tipo!r}. Use {TIPOS_INSTALACAO}.")
        if not isinstance(self.regiao, str) or not self.regiao:
            raise ValueError(f"Região da obra inválida: {self.regiao!r}")
        if self.custo_estimado < -_TOL:
            raise ValueError(f"custo_estimado negativo: {self.custo_estimado}")


@dataclass(frozen=True)
class ContextoTurnoPrefeito:
    """Estado público do turno passado ao prefeito (estado_real só vai para o Oráculo)."""

    turno: int
    turnos_max: int
    saldo: float
    proposta_alimentacao: PropostaAlimentacao
    proposta_saude: PropostaSaude
    deposito: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    posto: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    fome: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    seguranca: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    notificados: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    doses_aplicadas_anterior: np.ndarray | None = None
    estado_real: CityState | None = None
    params_reais: Any = None

    def __post_init__(self) -> None:
        if self.turno < 0:
            raise ValueError(f"turno não pode ser negativo: {self.turno}")
        if self.turnos_max < 1:
            raise ValueError(f"turnos_max deve ser >= 1, recebeu {self.turnos_max}")
        if self.saldo < -_TOL:
            raise ValueError(f"saldo não pode ser negativo: {self.saldo}")

        for campo, dtype in (
            ("deposito", bool),
            ("posto", bool),
            ("fome", float),
            ("seguranca", int),
            ("notificados", float),
        ):
            object.__setattr__(self, campo, np.asarray(getattr(self, campo), dtype=dtype))

        if self.doses_aplicadas_anterior is not None:
            object.__setattr__(
                self,
                "doses_aplicadas_anterior",
                np.asarray(self.doses_aplicadas_anterior, dtype=float),
            )


@dataclass(frozen=True)
class DecisaoPrefeito:
    obra: EscolhaObra | None
    alocacao_alimentacao: AlocacaoAlimentacao
    alocacao_saude: AlocacaoSaude
    diagnostico: dict[str, Any] = field(default_factory=dict)

    @property
    def custo_obra(self) -> float:
        return 0.0 if self.obra is None else max(0.0, float(self.obra.custo_estimado))

    @property
    def gasto_planejado_total(self) -> float:
        return (
            self.custo_obra
            + float(self.alocacao_alimentacao.verba_total)
            + float(self.alocacao_saude.verba_total)
        )


def criar_contexto_turno(
    estado: CityState,
    cidade: Cidade,
    proposta_alimentacao: PropostaAlimentacao,
    proposta_saude: PropostaSaude,
    *,
    doses_aplicadas_anterior: np.ndarray | None = None,
    incluir_estado_real: bool = False,
) -> ContextoTurnoPrefeito:
    if estado.fome.shape != (cidade.n,):
        raise ValueError(f"estado.fome deve ter shape ({cidade.n},), recebeu {estado.fome.shape}")
    if estado.deposito.shape != (len(cidade.regioes),):
        raise ValueError(
            f"estado.deposito deve ter shape ({len(cidade.regioes)},), recebeu {estado.deposito.shape}"
        )

    return ContextoTurnoPrefeito(
        turno=int(estado.turno),
        turnos_max=int(estado.params.turnos_max),
        saldo=float(estado.saldo),
        proposta_alimentacao=proposta_alimentacao,
        proposta_saude=proposta_saude,
        deposito=estado.deposito.copy(),
        posto=estado.posto.copy(),
        fome=estado.fome.copy(),
        seguranca=estado.seguranca.copy(),
        notificados=estado.notificados.copy(),
        doses_aplicadas_anterior=(
            None
            if doses_aplicadas_anterior is None
            else np.asarray(doses_aplicadas_anterior, dtype=float).copy()
        ),
        estado_real=estado if incluir_estado_real else None,
        params_reais=estado.params if incluir_estado_real else None,
    )


def alocar_saude_proporcional(
    cidade: Cidade, pedidos: np.ndarray, verba_disponivel: float
) -> AlocacaoSaude:
    n_regioes = len(cidade.regioes)
    verba = max(0.0, float(verba_disponivel))
    pedidos_arr = np.maximum(0.0, np.asarray(pedidos, dtype=float))
    if pedidos_arr.shape != (n_regioes,):
        raise ValueError(f"pedidos deve ter shape ({n_regioes},), recebeu {pedidos_arr.shape}")

    total_pedido = float(pedidos_arr.sum())
    if verba <= _TOL or total_pedido <= _TOL:
        return AlocacaoSaude(verba_saude=np.zeros(n_regioes, dtype=float))
    if verba >= total_pedido:
        return AlocacaoSaude(verba_saude=pedidos_arr.copy())

    verba_saude = pedidos_arr * (verba / total_pedido)
    excesso = float(verba_saude.sum()) - verba
    if excesso > 0.0:
        maior_idx = int(np.argmax(verba_saude))
        verba_saude[maior_idx] = max(0.0, float(verba_saude[maior_idx]) - excesso)
    return AlocacaoSaude(verba_saude=verba_saude)


def alocar_reativo(
    cidade: Cidade, contexto: ContextoTurnoPrefeito
) -> tuple[AlocacaoAlimentacao, AlocacaoSaude, float]:
    """Alocação reativa: garante o mínimo de alimentação e reparte o resto na saúde."""
    saldo = max(0.0, float(contexto.saldo))
    verba_alim = min(saldo, max(0.0, float(contexto.proposta_alimentacao.custo_minimo)))
    aloc_alim = AlocacaoAlimentacao(verba_total=verba_alim, reserva_regional=None)
    aloc_saude = alocar_saude_proporcional(
        cidade, contexto.proposta_saude.pedido, max(0.0, saldo - verba_alim)
    )
    caixa = max(0.0, saldo - verba_alim - aloc_saude.verba_total)
    return aloc_alim, aloc_saude, caixa


class PrefeitoBase(ABC):
    nome: str = ""

    def __init__(self, cidade: Cidade, params: Any = None) -> None:
        if self.nome not in PREFEITOS_VALIDOS:
            raise ValueError(f"Prefeito inválido: {self.nome!r}. Use {PREFEITOS_VALIDOS}.")
        self.cidade = cidade
        self.params_publicos = _filtrar_params_publicos(params)
        self.ultima_decisao: DecisaoPrefeito | None = None

    def _param_publico(self, nome: str, padrao: float | None = None) -> float:
        if self.params_publicos is not None and hasattr(self.params_publicos, nome):
            return float(getattr(self.params_publicos, nome))
        if padrao is not None:
            return float(padrao)
        raise KeyError(f"Parâmetro público ausente: {nome!r}")

    def alocar_saude_proporcional(
        self, pedidos: np.ndarray, verba_disponivel: float
    ) -> AlocacaoSaude:
        return alocar_saude_proporcional(self.cidade, pedidos, verba_disponivel)

    def _validar_decisao(
        self, contexto: ContextoTurnoPrefeito, decisao: DecisaoPrefeito
    ) -> None:
        n_regioes = len(self.cidade.regioes)

        if decisao.obra is not None:
            if decisao.obra.regiao not in self.cidade.regioes:
                raise ValueError(f"Obra apontou região desconhecida: {decisao.obra.regiao!r}")
            idx_reg = self.cidade.regioes.index(decisao.obra.regiao)
            existentes = (
                contexto.deposito if decisao.obra.tipo == "deposito" else contexto.posto
            )
            if existentes.size > 0:
                if existentes.shape != (n_regioes,):
                    raise ValueError(
                        f"Vetor de instalações deve ter shape ({n_regioes},), recebeu {existentes.shape}"
                    )
                if existentes[idx_reg]:
                    raise ValueError(
                        f"Obra duplicada: região {decisao.obra.regiao!r} já possui {decisao.obra.tipo}."
                    )

        if decisao.alocacao_saude.verba_saude.shape != (n_regioes,):
            raise ValueError(
                f"verba_saude deve ter shape ({n_regioes},), recebeu {decisao.alocacao_saude.verba_saude.shape}"
            )
        reserva = decisao.alocacao_alimentacao.reserva_regional
        if reserva is not None and reserva.shape != (n_regioes,):
            raise ValueError(f"reserva_regional deve ter shape ({n_regioes},), recebeu {reserva.shape}")

        saldo = max(0.0, float(contexto.saldo))
        if decisao.gasto_planejado_total > saldo + _TOL:
            raise ValueError(
                f"Invariante orçamentária violada em {self.nome}: "
                f"gasto_planejado ({decisao.gasto_planejado_total:.4f}) > saldo ({saldo:.4f})."
            )

    def decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        decisao = self._decidir(contexto)
        self._validar_decisao(contexto, decisao)
        self.ultima_decisao = decisao
        return decisao

    @abstractmethod
    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito: ...

    def resetar(self) -> None:
        self.ultima_decisao = None
        self._resetar_estado_interno()

    def _resetar_estado_interno(self) -> None:
        return None

    def clonar(self, nova_cidade: Cidade | None = None) -> Self:
        copia = copy.copy(self)
        if nova_cidade is not None:
            copia.cidade = nova_cidade
        copia.params_publicos = copy.deepcopy(self.params_publicos)
        copia.ultima_decisao = copy.deepcopy(self.ultima_decisao)
        copia._clonar_estado_interno(self)
        return copia

    def _clonar_estado_interno(self, origem: Self) -> None:
        return None
