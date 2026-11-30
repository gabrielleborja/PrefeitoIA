# prefeito guloso: avalia economia operacional por obra e decide pelo menor payback
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.environment.cidade import Cidade
from src.environment.instalacoes import (
    TIPOS_INSTALACAO,
    TipoInstalacao,
    custo_construcao,
    custo_manutencao_regiao,
)

from .prefeito_base import (
    ContextoTurnoPrefeito,
    DecisaoPrefeito,
    EscolhaObra,
    PrefeitoBase,
)
from .propostas import AlocacaoAlimentacao

_TOL = 1e-9


@dataclass(frozen=True)
class AvaliacaoObra:
    """Resultado da análise econômica de uma obra candidata no turno."""

    tipo: TipoInstalacao
    regiao: str
    custo_obra: float
    economia_bruta_turno: float
    manutencao_turno: float
    economia_liquida_turno: float
    payback: float | None
    aprovada: bool
    motivo_rejeicao: str | None = None


class PrefeitoGuloso(PrefeitoBase):
    """Heurística míope que escolhe obras pelo menor payback operacional."""

    nome: str = "guloso"

    def __init__(
        self,
        cidade: Cidade,
        params: Any,
        *,
        payback_max: float | None = None,
        folga_minima_saude: float = 0.0,
    ) -> None:
        if params is None:
            raise ValueError("PrefeitoGuloso requer `params` para calcular custos e duração.")
        if payback_max is not None and payback_max <= 0.0:
            raise ValueError(f"payback_max deve ser > 0, recebeu {payback_max}")
        if folga_minima_saude < 0.0:
            raise ValueError(
                f"folga_minima_saude não pode ser negativa: {folga_minima_saude}"
            )
        super().__init__(cidade, params)
        self.payback_max: float | None = (
            None if payback_max is None else float(payback_max)
        )
        self.folga_minima_saude: float = float(folga_minima_saude)

    def _economia_bruta_deposito(
        self, contexto: ContextoTurnoPrefeito, idx_reg: int
    ) -> float:
        t_seg = max(1.0, self._param_publico("duracao_seguranca"))
        t_seg_dep = max(1.0, self._param_publico("duracao_seguranca_dep"))
        prop_alim = contexto.proposta_alimentacao
        custo_atual = (
            float(prop_alim.custo_ciclo[idx_reg])
            if idx_reg < prop_alim.custo_ciclo.size
            else 0.0
        )
        custo_dep = (
            float(prop_alim.custo_ciclo_dep[idx_reg])
            if idx_reg < prop_alim.custo_ciclo_dep.size
            else custo_atual
        )
        return max(0.0, (custo_atual / t_seg) - (custo_dep / t_seg_dep))

    def _economia_bruta_posto(
        self, contexto: ContextoTurnoPrefeito, idx_reg: int
    ) -> float:
        custo_km = max(0.0, self._param_publico("custo_km"))
        por_regiao = contexto.proposta_saude.por_regiao
        if idx_reg >= len(por_regiao):
            return 0.0
        prop_reg = por_regiao[idx_reg]
        reducao_dist = max(0.0, float(prop_reg.dist_rota) - float(prop_reg.dist_rota_posto))
        return reducao_dist * custo_km

    def _avaliar_candidata(
        self,
        contexto: ContextoTurnoPrefeito,
        tipo: TipoInstalacao,
        idx_reg: int,
        nome_reg: str,
        orcamento_obra: float,
        turnos_restantes: int,
    ) -> AvaliacaoObra:
        custo_obra = custo_construcao(self.cidade, self.params_publicos, tipo, idx_reg)
        manut = custo_manutencao_regiao(self.cidade, self.params_publicos, tipo, idx_reg)
        calculadores = {
            "deposito": self._economia_bruta_deposito,
            "posto": self._economia_bruta_posto,
        }
        eco_bruta = calculadores[tipo](contexto, idx_reg)
        eco_liq = eco_bruta - manut

        if eco_liq <= _TOL:
            return AvaliacaoObra(
                tipo=tipo,
                regiao=nome_reg,
                custo_obra=custo_obra,
                economia_bruta_turno=eco_bruta,
                manutencao_turno=manut,
                economia_liquida_turno=eco_liq,
                payback=None,
                aprovada=False,
                motivo_rejeicao="economia_liquida_nao_positiva",
            )

        payback = custo_obra / eco_liq
        motivo: str | None = None
        if custo_obra > orcamento_obra + _TOL:
            motivo = "saldo_insuficiente"
        elif payback > turnos_restantes + _TOL:
            motivo = "payback_excede_turnos_restantes"
        elif self.payback_max is not None and payback > self.payback_max + _TOL:
            motivo = "payback_excede_limite"

        return AvaliacaoObra(
            tipo=tipo,
            regiao=nome_reg,
            custo_obra=custo_obra,
            economia_bruta_turno=eco_bruta,
            manutencao_turno=manut,
            economia_liquida_turno=eco_liq,
            payback=payback,
            aprovada=(motivo is None),
            motivo_rejeicao=motivo,
        )

    def avaliar_obras_candidatas(
        self,
        contexto: ContextoTurnoPrefeito,
        orcamento_obra: float,
        turnos_restantes: int,
    ) -> list[AvaliacaoObra]:
        """Avalia todas as instalações ainda não construídas por região."""
        n_regioes = len(self.cidade.regioes)
        dep = (
            contexto.deposito
            if contexto.deposito.size == n_regioes
            else np.zeros(n_regioes, dtype=bool)
        )
        posto = (
            contexto.posto
            if contexto.posto.size == n_regioes
            else np.zeros(n_regioes, dtype=bool)
        )
        existentes_por_tipo = {"deposito": dep, "posto": posto}

        avaliacoes: list[AvaliacaoObra] = []
        for tipo in TIPOS_INSTALACAO:
            existentes = existentes_por_tipo[tipo]
            for idx_reg, regiao in enumerate(self.cidade.regioes):
                if bool(existentes[idx_reg]):
                    continue
                avaliacoes.append(
                    self._avaliar_candidata(
                        contexto,
                        tipo,
                        idx_reg,
                        str(regiao),
                        orcamento_obra,
                        turnos_restantes,
                    )
                )
        return avaliacoes

    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        saldo = max(0.0, float(contexto.saldo))
        minimo_alimentacao = max(0.0, float(contexto.proposta_alimentacao.custo_minimo))
        verba_alimentacao = min(saldo, minimo_alimentacao)
        folga_apos_fome = max(0.0, saldo - verba_alimentacao)

        reserva_saude = min(
            folga_apos_fome,
            min(self.folga_minima_saude, max(0.0, float(contexto.proposta_saude.pedido_total))),
        )
        orcamento_obra = max(0.0, folga_apos_fome - reserva_saude)
        turnos_restantes = max(0, int(contexto.turnos_max) - int(contexto.turno))

        avaliacoes = self.avaliar_obras_candidatas(
            contexto, orcamento_obra, turnos_restantes
        )
        aprovadas = [av for av in avaliacoes if av.aprovada and av.payback is not None]

        melhor: AvaliacaoObra | None = None
        if aprovadas:
            melhor = min(
                aprovadas,
                key=lambda av: (
                    float(av.payback),
                    -av.economia_liquida_turno,
                    av.tipo,
                    av.regiao,
                ),
            )

        obra = (
            None
            if melhor is None
            else EscolhaObra(
                tipo=melhor.tipo,
                regiao=melhor.regiao,
                custo_estimado=melhor.custo_obra,
            )
        )
        custo_obra = 0.0 if obra is None else obra.custo_estimado

        folga_saude = max(0.0, saldo - verba_alimentacao - custo_obra)
        aloc_saude = self.alocar_saude_proporcional(
            contexto.proposta_saude.pedido, folga_saude
        )
        verba_saude = aloc_saude.verba_total
        caixa_preservado = max(0.0, saldo - verba_alimentacao - custo_obra - verba_saude)

        return DecisaoPrefeito(
            obra=obra,
            alocacao_alimentacao=AlocacaoAlimentacao(
                verba_total=verba_alimentacao,
                reserva_regional=None,
            ),
            alocacao_saude=aloc_saude,
            diagnostico={
                "estrategia": self.nome,
                "turno": contexto.turno,
                "turnos_restantes": turnos_restantes,
                "saldo_inicial": saldo,
                "minimo_alimentacao": minimo_alimentacao,
                "verba_alimentacao": verba_alimentacao,
                "verba_saude": verba_saude,
                "custo_obra": custo_obra,
                "caixa_preservado": caixa_preservado,
                "payback_escolhido": None if melhor is None else melhor.payback,
                "economia_liquida_escolhida": (
                    None if melhor is None else melhor.economia_liquida_turno
                ),
                "avaliacoes": [
                    {
                        "tipo": av.tipo,
                        "regiao": av.regiao,
                        "custo_obra": av.custo_obra,
                        "economia_bruta_turno": av.economia_bruta_turno,
                        "manutencao_turno": av.manutencao_turno,
                        "economia_liquida_turno": av.economia_liquida_turno,
                        "payback": av.payback,
                        "aprovada": av.aprovada,
                        "motivo_rejeicao": av.motivo_rejeicao,
                    }
                    for av in avaliacoes
                ],
            },
        )
