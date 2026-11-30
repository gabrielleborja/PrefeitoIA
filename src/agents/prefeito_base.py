# contrato base compartilhado pelos quatro prefeitos (Reativo, Guloso, Nível 3 e Oráculo)
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, is_dataclass
from types import SimpleNamespace
from typing import Any, Self

from src.environment.cidade import Cidade
from src.environment.instalacoes import (
    TIPOS_INSTALACAO,
    TipoInstalacao,
    regioes_com_deposito,
    regioes_com_posto,
)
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
    """Visão pública do turno entregue ao prefeito no Passo 4.

    `state_real` e `params_reais` permanecem `None` para Reativo, Guloso e Nível 3,
    sendo preenchidos exclusivamente quando se executa o Prefeito Oráculo.
    """

    turno: int
    turnos_max: int
    saldo: float
    proposta_alimentacao: PropostaAlimentacao
    proposta_saude: PropostaSaude
    regioes_com_deposito: frozenset[str] = field(default_factory=frozenset)
    regioes_com_posto: frozenset[str] = field(default_factory=frozenset)
    fome: dict[str, float] = field(default_factory=dict)
    seguranca: dict[str, int] = field(default_factory=dict)
    notificados: dict[str, float] = field(default_factory=dict)
    doses_aplicadas_anterior: dict[str, float] | None = None
    state_real: CityState | None = None
    params_reais: Any = None

    def __post_init__(self) -> None:
        if self.turno < 0:
            raise ValueError(f"turno não pode ser negativo: {self.turno}")
        if self.turnos_max < 1:
            raise ValueError(f"turnos_max deve ser >= 1, recebeu {self.turnos_max}")
        if self.saldo < -_TOL:
            raise ValueError(f"saldo não pode ser negativo: {self.saldo}")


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
    doses_aplicadas_anterior: dict[str, float] | None = None,
    incluir_estado_real: bool = False,
) -> ContextoTurnoPrefeito:
    """Monta `ContextoTurnoPrefeito` a partir do estado e propostas do turno."""
    return ContextoTurnoPrefeito(
        turno=int(state.turno),
        turnos_max=int(state.params.turnos_max),
        saldo=float(state.saldo),
        proposta_alimentacao=proposta_alimentacao,
        proposta_saude=proposta_saude,
        regioes_com_deposito=regioes_com_deposito(state, cidade),
        regioes_com_posto=regioes_com_posto(state, cidade),
        fome={b: float(state.fome[i]) for i, b in enumerate(cidade.ids)},
        seguranca={b: int(state.seguranca[i]) for i, b in enumerate(cidade.ids)},
        notificados={b: float(state.notificados[i]) for i, b in enumerate(cidade.ids)},
        doses_aplicadas_anterior=(
            None
            if doses_aplicadas_anterior is None
            else dict(doses_aplicadas_anterior)
        ),
        state_real=state if incluir_estado_real else None,
        params_reais=state.params if incluir_estado_real else None,
    )


def alocar_saude_proporcional(
    cidade: Cidade, pedidos: dict[str, float], verba_disponivel: float
) -> AlocacaoSaude:
    """Divide `verba_disponivel` entre regiões proporcionalmente aos pedidos."""
    verba = max(0.0, float(verba_disponivel))
    regioes = [str(r) for r in cidade.regioes]
    pedidos_limpos = {r: max(0.0, float(pedidos.get(r, 0.0))) for r in regioes}
    total_pedido = sum(pedidos_limpos.values())

    if verba <= _TOL or total_pedido <= _TOL:
        return AlocacaoSaude(verba_saude={r: 0.0 for r in regioes})

    if verba >= total_pedido:
        return AlocacaoSaude(verba_saude=pedidos_limpos)

    fator = verba / total_pedido
    verba_saude = {r: pedidos_limpos[r] * fator for r in regioes}
    excesso = sum(verba_saude.values()) - verba
    if excesso > 0.0:
        maior_regiao = max(regioes, key=lambda r: verba_saude[r])
        verba_saude[maior_regiao] = max(0.0, verba_saude[maior_regiao] - excesso)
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
        self, pedidos: dict[str, float], verba_disponivel: float
    ) -> AlocacaoSaude:
        """Divide `verba_disponivel` entre regiões proporcionalmente aos pedidos."""
        return alocar_saude_proporcional(self.cidade, pedidos, verba_disponivel)

    def _validar_decisao(
        self, contexto: ContextoTurnoPrefeito, decisao: DecisaoPrefeito
    ) -> None:
        if decisao.obra is not None:
            regioes_validas = set(self.cidade.regioes)
            if decisao.obra.regiao not in regioes_validas:
                raise ValueError(
                    f"Obra apontou região desconhecida: {decisao.obra.regiao!r}"
                )
            existentes = (
                contexto.regioes_com_deposito
                if decisao.obra.tipo == "deposito"
                else contexto.regioes_com_posto
            )
            if decisao.obra.regiao in existentes:
                raise ValueError(
                    f"Obra duplicada: região {decisao.obra.regiao!r} já possui "
                    f"{decisao.obra.tipo}."
                )

        regioes_conhecidas = set(self.cidade.regioes)
        for reg in decisao.alocacao_saude.verba_saude:
            if reg not in regioes_conhecidas:
                raise ValueError(f"Região desconhecida em alocacao_saude: {reg!r}")
        for reg in decisao.alocacao_alimentacao.reserva_regional:
            if reg not in regioes_conhecidas:
                raise ValueError(f"Região desconhecida em reserva_regional: {reg!r}")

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
