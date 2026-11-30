# prefeito reativo (nível 0): sem obras, prioridade para alimentação e saúde proporcional
from __future__ import annotations

from .prefeito_base import ContextoTurnoPrefeito, DecisaoPrefeito, PrefeitoBase
from .propostas import AlocacaoAlimentacao


class PrefeitoReativo(PrefeitoBase):
    """Política reativa turno a turno (baseline sem obras nem planejamento futuro)."""

    nome: str = "reativo"

    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        saldo = max(0.0, float(contexto.saldo))
        minimo_alimentacao = max(0.0, float(contexto.proposta_alimentacao.custo_minimo))
        verba_alimentacao = min(saldo, minimo_alimentacao)

        aloc_alimentacao = AlocacaoAlimentacao(
            verba_total=verba_alimentacao,
            reserva_regional=None,
        )

        folga = max(0.0, saldo - verba_alimentacao)
        aloc_saude = self.alocar_saude_proporcional(
            contexto.proposta_saude.pedido,
            folga,
        )

        verba_saude = aloc_saude.verba_total
        caixa_preservado = max(0.0, saldo - verba_alimentacao - verba_saude)

        return DecisaoPrefeito(
            obra=None,
            alocacao_alimentacao=aloc_alimentacao,
            alocacao_saude=aloc_saude,
            diagnostico={
                "estrategia": self.nome,
                "turno": contexto.turno,
                "saldo_inicial": saldo,
                "minimo_alimentacao": minimo_alimentacao,
                "pedido_saude_total": float(contexto.proposta_saude.pedido_total),
                "verba_alimentacao": verba_alimentacao,
                "verba_saude": verba_saude,
                "custo_obra": 0.0,
                "caixa_preservado": caixa_preservado,
            },
        )
