# contrato base compartilhado pelos quatro prefeitos (Reativo, Guloso, Nível 3 e Oráculo)
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, is_dataclass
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

PREFEITOS_VALIDOS: tuple[str, ...] = ("reativo", "guloso", "nivel3", "oraculo")
PARAMETROS_OCULTOS_DOENCA: frozenset[str] = frozenset(
    {"beta0", "acoplamento_fome", "contagio_vizinhos"}
)

_TOL = 1e-9


def _bool_vazio() -> np.ndarray:
    return np.zeros(0, dtype=bool)


def _float_vazio() -> np.ndarray:
    return np.zeros(0, dtype=float)


def _int_vazio() -> np.ndarray:
    return np.zeros(0, dtype=int)


def _filtrar_params_publicos(params: Any) -> SimpleNamespace | None:
    """Remove parâmetros epidemiológicos ocultos para garantir observabilidade parcial."""
    if params is None:
        return None
    if isinstance(params, dict):
        itens = params.items()
    elif is_dataclass(params):
        itens = ((nome, getattr(params, nome)) for nome in params.__dataclass_fields__)
    else:
        itens = (
            (nome, getattr(params, nome))
            for nome in dir(params)
            if not nome.startswith("_") and not callable(getattr(params, nome))
        )
    filtrados = {
        chave: valor
        for chave, valor in itens
        if chave not in PARAMETROS_OCULTOS_DOENCA
    }
    return SimpleNamespace(**filtrados)


@dataclass(frozen=True)
class EscolhaObra:
    """Decisão opcional de construção de uma única instalação no turno."""

    tipo: TipoInstalacao
    regiao: str
    custo_estimado: float = 0.0

    def __post_init__(self) -> None:
        if self.tipo not in TIPOS_INSTALACAO:
            raise ValueError(
                f"Tipo de obra inválido: {self.tipo!r}. Use um de {TIPOS_INSTALACAO}."
            )
        if not isinstance(self.regiao, str) or not self.regiao:
            raise ValueError(f"Região da obra inválida: {self.regiao!r}")
        if self.custo_estimado < -_TOL:
            raise ValueError(
                f"custo_estimado não pode ser negativo: {self.custo_estimado}"
            )


@dataclass(frozen=True)
class ContextoTurnoPrefeito:
    """Visão pública do turno entregue ao prefeito no Passo 4 (arrays na ordem de cidade.ids/regioes).

    `state_real` e `params_reais` permanecem `None` para Reativo, Guloso e Nível 3,
    sendo preenchidos exclusivamente quando se executa o Prefeito Oráculo.
    """

    turno: int
    turnos_max: int
    saldo: float
    proposta_alimentacao: PropostaAlimentacao
    proposta_saude: PropostaSaude
    deposito: np.ndarray = field(default_factory=_bool_vazio)
    posto: np.ndarray = field(default_factory=_bool_vazio)
    fome: np.ndarray = field(default_factory=_float_vazio)
    seguranca: np.ndarray = field(default_factory=_int_vazio)
    notificados: np.ndarray = field(default_factory=_float_vazio)
    doses_aplicadas_anterior: np.ndarray | None = None
    state_real: CityState | None = None
    params_reais: Any = None

    def __post_init__(self) -> None:
        if self.turno < 0:
            raise ValueError(f"turno não pode ser negativo: {self.turno}")
        if self.turnos_max < 1:
            raise ValueError(f"turnos_max deve ser >= 1, recebeu {self.turnos_max}")
        if self.saldo < -_TOL:
            raise ValueError(f"saldo não pode ser negativo: {self.saldo}")

        object.__setattr__(self, "deposito", np.asarray(self.deposito, dtype=bool))
        object.__setattr__(self, "posto", np.asarray(self.posto, dtype=bool))
        object.__setattr__(self, "fome", np.asarray(self.fome, dtype=float))
        object.__setattr__(self, "seguranca", np.asarray(self.seguranca, dtype=int))
        object.__setattr__(self, "notificados", np.asarray(self.notificados, dtype=float))
        if self.doses_aplicadas_anterior is not None:
            object.__setattr__(
                self,
                "doses_aplicadas_anterior",
                np.asarray(self.doses_aplicadas_anterior, dtype=float),
            )


@dataclass(frozen=True)
class DecisaoPrefeito:
    """Saída única padronizada de qualquer prefeito no turno."""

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
    state: CityState,
    cidade: Cidade,
    proposta_alimentacao: PropostaAlimentacao,
    proposta_saude: PropostaSaude,
    *,
    doses_aplicadas_anterior: np.ndarray | None = None,
    incluir_estado_real: bool = False,
) -> ContextoTurnoPrefeito:
    """Monta `ContextoTurnoPrefeito` a partir do estado e propostas do turno."""
    if state.fome.shape != (cidade.n,):
        raise ValueError(
            f"state.fome deve ter shape ({cidade.n},), recebeu {state.fome.shape}"
        )
    if state.deposito.shape != (len(cidade.regioes),):
        raise ValueError(
            f"state.deposito deve ter shape ({len(cidade.regioes)},), recebeu {state.deposito.shape}"
        )

    return ContextoTurnoPrefeito(
        turno=int(state.turno),
        turnos_max=int(state.params.turnos_max),
        saldo=float(state.saldo),
        proposta_alimentacao=proposta_alimentacao,
        proposta_saude=proposta_saude,
        deposito=state.deposito.copy(),
        posto=state.posto.copy(),
        fome=state.fome.copy(),
        seguranca=state.seguranca.copy(),
        notificados=state.notificados.copy(),
        doses_aplicadas_anterior=(
            None
            if doses_aplicadas_anterior is None
            else np.asarray(doses_aplicadas_anterior, dtype=float).copy()
        ),
        state_real=state if incluir_estado_real else None,
        params_reais=state.params if incluir_estado_real else None,
    )


def alocar_saude_proporcional(
    cidade: Cidade, pedidos: np.ndarray, verba_disponivel: float
) -> AlocacaoSaude:
    """Divide `verba_disponivel` entre regiões proporcionalmente ao array `pedidos`."""
    n_regioes = len(cidade.regioes)
    verba = max(0.0, float(verba_disponivel))
    pedidos_arr = np.maximum(0.0, np.asarray(pedidos, dtype=float))
    if pedidos_arr.shape != (n_regioes,):
        raise ValueError(
            f"pedidos deve ter shape ({n_regioes},), recebeu {pedidos_arr.shape}"
        )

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


class PrefeitoBase(ABC):
    """Classe base para os prefeitos (Reativo, Guloso, Nível 3 e Oráculo)."""

    nome: str = ""

    def __init__(self, cidade: Cidade, params: Any = None) -> None:
        if not self.nome or self.nome not in PREFEITOS_VALIDOS:
            raise ValueError(
                f"Identificador de prefeito inválido: {self.nome!r}. "
                f"Use um de {PREFEITOS_VALIDOS}."
            )
        self.cidade: Cidade = cidade
        self.params_publicos: SimpleNamespace | None = _filtrar_params_publicos(params)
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
        """Divide `verba_disponivel` entre regiões proporcionalmente ao array `pedidos`."""
        return alocar_saude_proporcional(self.cidade, pedidos, verba_disponivel)

    def _validar_decisao(
        self, contexto: ContextoTurnoPrefeito, decisao: DecisaoPrefeito
    ) -> None:
        n_regioes = len(self.cidade.regioes)

        if decisao.obra is not None:
            if decisao.obra.regiao not in self.cidade.regioes:
                raise ValueError(
                    f"Obra apontou região desconhecida: {decisao.obra.regiao!r}"
                )
            idx_reg = self.cidade.regioes.index(decisao.obra.regiao)
            existentes = (
                contexto.deposito
                if decisao.obra.tipo == "deposito"
                else contexto.posto
            )
            if existentes.size > 0:
                if existentes.shape != (n_regioes,):
                    raise ValueError(
                        f"Vetor de instalações deve ter shape ({n_regioes},), recebeu {existentes.shape}"
                    )
                if bool(existentes[idx_reg]):
                    raise ValueError(
                        f"Obra duplicada: região {decisao.obra.regiao!r} já possui "
                        f"{decisao.obra.tipo}."
                    )

        if decisao.alocacao_saude.verba_saude.shape != (n_regioes,):
            raise ValueError(
                f"verba_saude deve ter shape ({n_regioes},), recebeu "
                f"{decisao.alocacao_saude.verba_saude.shape}"
            )
        reserva = decisao.alocacao_alimentacao.reserva_regional
        if reserva is not None and reserva.shape != (n_regioes,):
            raise ValueError(
                f"reserva_regional deve ter shape ({n_regioes},), recebeu {reserva.shape}"
            )

        gasto_total = decisao.gasto_planejado_total
        saldo = max(0.0, float(contexto.saldo))
        if gasto_total > saldo + _TOL:
            raise ValueError(
                f"Invariante orçamentária violada em {self.nome}: "
                f"gasto_planejado ({gasto_total:.4f}) > saldo ({saldo:.4f})."
            )

    def decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        """Executa a tomada de decisão do turno e valida a invariante financeira."""
        decisao = self._decidir(contexto)
        self._validar_decisao(contexto, decisao)
        self.ultima_decisao = decisao
        return decisao

    @abstractmethod
    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        """Implementação específica da política de cada prefeito."""

    def resetar(self) -> None:
        """Reinicia o estado interno entre episódios/seeds."""
        self.ultima_decisao = None
        self._resetar_estado_interno()

    def _resetar_estado_interno(self) -> None:
        return None

    def clonar(self, nova_cidade: Cidade | None = None) -> Self:
        """Cria cópia independente do prefeito."""
        copia = copy.copy(self)
        if nova_cidade is not None:
            copia.cidade = nova_cidade
        copia.params_publicos = copy.deepcopy(self.params_publicos)
        copia.ultima_decisao = copy.deepcopy(self.ultima_decisao)
        copia._clonar_estado_interno(self)
        return copia

    def _clonar_estado_interno(self, origem: Self) -> None:
        return None
